"""Compare settings across seeds: every condition × every seed, headless and in parallel.

    uv run python -m sim.experiment plasticity --vary brain.plasticity=none,oja --seeds 4

--vary lists the values to compare. Give it more than once to cross them:

    ... --vary brain.plasticity=none,oja --vary predation.enabled=false,true     (4 conditions)

--arm adds one named condition, set apart from a "default" baseline, to test changes one at a time:

    ... --arm mixed:world.animal_share=0.5 --arm living:world.food_growth=living     (3 conditions)

--set fixes a setting in every condition. Everything goes to runs/exp/<name>/: a save, a log and a
.json of measurements for each run, then results.csv (a row per run) and summary.md (a row per
condition). Run the same command again to pick up where it stopped: finished runs are kept and
interrupted ones start over.

Each measurement is averaged over the last fifth of the run, sampled every 500 ticks, so one odd
moment doesn't decide it. A run "took off" if its population kept itself going, needing no random
newcomers over that last fifth; the takeoff tick is when the last newcomers arrived. (Not a population
size, because worlds differ in how many they can feed.) Runs that didn't are counted, but left out of
the averages: they are mostly near-random newcomers, which say nothing about what evolved.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import signal
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import active_children, get_context
from pathlib import Path

# Runs are the unit of parallelism; without this each one also starts a thread per core. Has to be
# set before numpy is imported, here and in the worker processes, which inherit it.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from .config import GROUPS, SimConfig, apply, to_dict
from .ecology import LINEAGE, Ecosystem

SAMPLE = 500                # ticks between measurements
TAIL = 0.2                  # share of the run, at its end, that measurements are averaged over
SIM_FILES = ("brain", "config", "ecology", "genome", "senses", "world")   # code that shapes a run

# key -> (column title, decimals)
METRICS = {
    "population": ("population", 0),
    "neurons": ("hidden neurons", 2),
    "connections": ("connections", 1),
    "eta": ("learning rate", 4),
    "eta_positive": ("share learning rate > 0", 2),
    "eye": ("eye gene", 2),
    "mass": ("mass", 2),
    "think": ("ticks per thought", 1),
    "generation": ("generation depth", 0),
    "lifespan": ("age at death", 0),
}


# ------------------------------------------------------------------ conditions
def check_setting(key, raw):
    """The value `key=raw` really sets. Exits on a typo or an out-of-range value, which apply()
    would skip or clamp, quietly giving conditions that aren't what their names say."""
    group, _, name = key.partition(".")
    f = getattr(SimConfig(), group).__dataclass_fields__.get(name) if group in dict(GROUPS) else None
    if f is None or "label" not in f.metadata:
        raise SystemExit(f"no setting called {key!r} (see sim/config.py)")
    if isinstance(f.default, bool):
        if raw.lower() not in ("1", "true", "on", "yes", "0", "false", "off", "no"):
            raise SystemExit(f"{key} is true or false, not {raw!r}")
        return raw.lower() in ("1", "true", "on", "yes")
    m = f.metadata
    if isinstance(f.default, str):
        if m["choices"] and raw not in m["choices"]:
            raise SystemExit(f"{key} can be {', '.join(m['choices'])}, not {raw!r}")
        return raw
    try:
        v = float(raw)
    except ValueError:
        raise SystemExit(f"{key} needs a number, not {raw!r}")
    if not math.isfinite(v) or (isinstance(f.default, int) and v != int(v)):
        raise SystemExit(f"{key} needs a {'whole' if isinstance(f.default, int) else 'finite'} number, not {raw!r}")
    if (m["lo"] is not None and v < m["lo"]) or (m["hi"] is not None and v > m["hi"]):
        raise SystemExit(f"{key}={raw} is outside its range, {m['lo']} to {m['hi']}")
    return type(f.default)(v)


def split_pair(pair):
    key, eq, value = pair.partition("=")
    if not eq or not value:
        raise SystemExit(f"expected GROUP.FIELD=VALUE, got {pair!r}")
    return key, value


def conditions(vary, fixed, arms=None):
    """{condition name: settings}: every --vary crossed with every other, or the baseline and each --arm."""
    base = {k: check_setting(k, v) for k, v in map(split_pair, fixed or [])}
    if arms:
        if vary:
            raise SystemExit("use --vary or --arm, not both")
        out = {"default": base}
        for arm in arms:
            name, _, pairs = arm.partition(":")
            if not re.fullmatch(r"[\w.-]*\w[\w.-]*", name) or not pairs:
                raise SystemExit(f"expected NAME:GROUP.FIELD=VALUE[,GROUP.FIELD=VALUE...], got {arm!r}")
            own = {k: check_setting(k, v) for k, v in map(split_pair, pairs.split(","))}
            if name.casefold() in {n.casefold() for n in out} or set(own) & set(base):   # files may ignore case
                raise SystemExit(f"--arm {name} repeats a name, or a setting that --set already fixes")
            out[name] = {**base, **own}
        return out
    axes = []
    for key, values in map(split_pair, vary or []):
        if key in base or key in [a[0][0] for a in axes]:
            raise SystemExit(f"{key} is set more than once")
        axis = [(key, check_setting(key, v)) for v in values.split(",")]
        if len({v for _, v in axis}) != len(axis):
            raise SystemExit(f"--vary {key} lists the same value twice")
        axes.append(axis)
    if not axes:
        return {"default": base}
    out = {}
    for combo in itertools.product(*axes):
        name = "_".join(f"{k.partition('.')[2]}={str(v).lower()}" for k, v in combo)
        out[name] = {**base, **dict(combo)}
    return out


def code_version():
    here = Path(__file__).parent
    return hashlib.sha256(b"".join((here / f"{f}.py").read_bytes() for f in SIM_FILES)).hexdigest()[:12]


# ------------------------------------------------------------------ one run
def measure(eco):
    """Population averages right now. None where a number would mean nothing."""
    al = eco.world.alive
    m = dict.fromkeys(METRICS)
    m["population"] = int(al.sum())
    if not al.any():
        return m
    m.update(neurons=eco.n_neurons[al].mean(), connections=eco.n_conns[al].mean(), eye=eco.senses.eye[al].mean(),
             mass=eco.world.mass[al].mean(), think=eco.brains.interval[al].mean(), generation=eco.generation[al].mean())
    if eco.cfg.brain.plasticity != "none":
        m.update(eta=eco.brains.eta[al].mean(), eta_positive=(eco.brains.eta[al] > 0).mean())
    return {k: None if v is None else round(float(v), 6) for k, v in m.items()}


def average(values):
    v = [x for x in values if x is not None]
    return sum(v) / len(v) if v else None


def ignore_interrupt():
    """Ctrl+C reaches the workers too, and one that caught it would just start the next queued run.
    They ignore it, and main() stops them."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run_one(job):
    """Runs in a worker process. The .json is written last, so its presence means the run finished."""
    out = Path(job["out"])
    cfg = SimConfig(seed=job["seed"])
    apply(cfg, job["settings"])
    eco = Ecosystem(cfg, out.name)
    ticks, start = job["ticks"], time.perf_counter()
    samples, last_new, seen = [], 0, eco.newcomers     # last_new: tick the latest newcomers arrived
    with open(f"{out}.log", "w") as log:
        for t in range(1, ticks + 1):
            eco.step()
            if eco.newcomers != seen:
                last_new, seen = t, eco.newcomers
            if t % SAMPLE == 0 or t == ticks:
                samples.append({"tick": t, **measure(eco)})
            if t % job["log_every"] == 0 or t == ticks:
                print(f"[{t:>8} ticks | {t / (time.perf_counter() - start):5.0f}/s] {eco.status()}",
                      file=log, flush=True)
    eco.save(f"{out}.npz")

    since = ticks * (1 - TAIL)
    tail = [s for s in samples if s["tick"] > since]
    final = {k: average([s[k] for s in tail]) for k in METRICS}
    lin = eco.lineage()
    born, died = lin[:, LINEAGE.index("tick")], lin[:, LINEAGE.index("died")]
    dead = died > since
    final["lifespan"] = float((died - born)[dead].mean()) if dead.any() else None
    took_off = last_new <= since and eco.world.alive.any()
    result = {**{k: job[k] for k in ("condition", "seed", "ticks", "settings", "code")},
              "takeoff": last_new if took_off else None,
              "births": eco.births, "eaten": eco.eaten, "newcomers": eco.newcomers,
              "seconds": round(time.perf_counter() - start), "final": final, "samples": samples,
              "config": to_dict(cfg)}
    tmp = Path(f"{out}.json.tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(f"{out}.json")
    return result


# ------------------------------------------------------------------ the summary
def p_value(a, b):
    """Two-sided permutation test: how often relabelling the runs at random gives a gap in means at
    least this big. Makes no assumption about how runs are spread; 4 against 4 can't go below 0.03."""
    pool = np.array(a + b, float)
    n, total = len(a), pool.sum()
    gap = abs(np.mean(a) - np.mean(b)) - 1e-9 * max(1.0, np.abs(pool).max())     # allow for rounding
    if math.comb(len(pool), n) <= 200_000:
        sums = np.array([pool[list(c)].sum() for c in itertools.combinations(range(len(pool)), n)])
        extra = 0
    else:
        rng = np.random.default_rng(0)
        sums = np.array([rng.permutation(pool)[:n].sum() for _ in range(20_000)])
        extra = 1                                   # count the real labelling as one of the draws
    gaps = np.abs(sums / n - (total - sums) / (len(pool) - n))
    return float(((gaps >= gap).sum() + extra) / (len(sums) + extra))


def table(head, rows):
    rows = [[str(c) for c in r] for r in [head, *rows]]
    w = [max(len(r[i]) for r in rows) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(c.ljust(n) for c, n in zip(r, w)) + " |"
    return "\n".join([line(rows[0]), "|" + "|".join("-" * (n + 2) for n in w) + "|", *map(line, rows[1:])])


def summarise(name, conds, results, ticks, seeds):
    """The summary as markdown: a row per condition, then each condition against the first."""
    def values(cond, key):
        return [r["final"][key] for r in results
                if r["condition"] == cond and r["takeoff"] is not None and r["final"][key] is not None]

    def cell(cond, key):
        v, d = values(cond, key), METRICS[key][1]
        if not v:
            return "–"
        return f"{np.mean(v):.{d}f}" + (f" ± {np.std(v, ddof=1):.{d}f}" if len(v) > 1 else "")

    rows = []
    for c in conds:
        mine = [r for r in results if r["condition"] == c]
        up = [r["takeoff"] for r in mine if r["takeoff"] is not None]
        rows.append([c, f"{len(up)} of {len(mine)}", f"{np.median(up):,.0f}" if up else "–",
                     *(cell(c, k) for k in METRICS)])
    text = [f"# {name}", "",
            f"{len(results)} of {len(conds) * seeds} runs, {ticks:,} ticks each. Mean ± standard deviation "
            f"across the runs that took off, over the last {TAIL:.0%} of each run.", "",
            table(["condition", "took off", "median takeoff tick", *(t for t, _ in METRICS.values())], rows)]

    first, *others = conds
    for c in others:
        rows = []
        for k, (title, d) in METRICS.items():
            a, b = values(first, k), values(c, k)
            if len(a) > 1 and len(b) > 1:
                rows.append([title, f"{np.mean(a):.{d}f}", f"{np.mean(b):.{d}f}",
                             f"{np.mean(b) - np.mean(a):+.{d}f}", f"{p_value(a, b):.3f}"])
        if rows:
            text += ["", f"## {c} against {first}", "", table(["", first, c, "difference", "p"], rows)]
    if others:
        text += ["", "p is from a permutation test on whole runs. Several measurements are compared at once, so "
                     "one p near 0.05 is weak evidence by itself."]
    return "\n".join(text) + "\n"


def write_csv(path, results):
    keys = sorted({k for r in results for k in r["settings"]})
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", *keys, "ticks", "takeoff", "births", "eaten", "newcomers", *METRICS])
        for r in results:
            w.writerow([r["condition"], r["seed"], *(r["settings"].get(k, "") for k in keys), r["ticks"],
                        r["takeoff"], r["births"], r["eaten"], r["newcomers"], *(r["final"][k] for k in METRICS)])


# ------------------------------------------------------------------ command line
def main():
    p = argparse.ArgumentParser(description="Run every condition with every seed and summarise the results.")
    p.add_argument("name", help="results go to runs/exp/<name>/")
    p.add_argument("--vary", action="append", metavar="GROUP.FIELD=A,B",
                   help="values to compare; repeat to cross settings. The first condition is the baseline")
    p.add_argument("--arm", action="append", metavar="NAME:GROUP.FIELD=VALUE[,...]",
                   help="a condition of its own, compared with a default baseline; repeat for more")
    p.add_argument("--set", action="append", metavar="GROUP.FIELD=VALUE", help="a setting for every condition")
    p.add_argument("--seeds", type=int, default=4, help="runs per condition, with seeds 0, 1, 2 … (default 4)")
    p.add_argument("--ticks", type=int, default=150_000)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                   help="runs at a time (default: all cores but two)")
    p.add_argument("--log-every", type=int, default=5000)
    a = p.parse_args()
    if not re.fullmatch(r"[\w.-]*\w[\w.-]*", a.name):
        p.error("the name can only use letters, digits, dots, dashes and underscores")
    if min(a.seeds, a.ticks, a.jobs, a.log_every) < 1:
        p.error("--seeds, --ticks, --jobs and --log-every must be at least 1")

    conds = conditions(a.vary, a.set, a.arm)
    folder = Path("runs/exp") / a.name
    code = code_version()
    results, todo = [], []
    for seed in range(a.seeds):             # seed by seed, so stopping early still leaves matched sets
        for cond, settings in conds.items():
            out = folder / f"{cond}-seed{seed}"
            job = dict(condition=cond, seed=seed, ticks=a.ticks, settings=settings, code=code,
                       out=str(out), log_every=a.log_every)
            done = Path(f"{out}.json")
            if not done.exists():
                todo.append(job)
                continue
            old = json.loads(done.read_text())
            differs = [k for k in ("ticks", "settings", "code") if old[k] != job[k]]
            if differs:
                raise SystemExit(f"{done} was made with different {' and '.join(differs)}, so it can't be mixed "
                                 "with this experiment. Use another name, or delete that folder")
            results.append(old)

    folder.mkdir(parents=True, exist_ok=True)
    print(f"{len(conds)} conditions × {a.seeds} seeds, {a.ticks:,} ticks each: {len(todo)} to run, "
          f"{len(results)} already done, {min(a.jobs, max(len(todo), 1))} at a time. Logs in {folder}/", flush=True)
    failed = []
    if todo:
        with ProcessPoolExecutor(min(a.jobs, len(todo)), mp_context=get_context("spawn"),
                                 initializer=ignore_interrupt) as pool:
            futures = {pool.submit(run_one, j): j for j in todo}
            try:
                for f in as_completed(futures):
                    j = futures[f]
                    label = f"{j['condition']}-seed{j['seed']}"
                    try:
                        r = f.result()
                    except Exception as e:      # keep the other runs; this one is retried next time
                        failed.append(label)
                        print(f"FAILED {label}: {type(e).__name__}: {e}", flush=True)
                        continue
                    results.append(r)
                    up = f"took off by tick {r['takeoff']:,}" if r["takeoff"] is not None else "never took off"
                    print(f"[{len(results)}/{len(conds) * a.seeds}] {label}: {up}, {r['seconds'] / 60:.0f} min",
                          flush=True)
            except KeyboardInterrupt:
                pool.shutdown(wait=False, cancel_futures=True)
                for worker in active_children():
                    worker.terminate()
                raise SystemExit(f"\nStopped with {len(results)} of {len(conds) * a.seeds} runs done. "
                                 "Run the same command to carry on")

    order = list(conds)
    results.sort(key=lambda r: (order.index(r["condition"]), r["seed"]))
    if results:
        text = summarise(a.name, conds, results, a.ticks, a.seeds)
        write_csv(folder / "results.csv", results)
        (folder / "summary.md").write_text(text)
        print(f"\n{text}\nSaved in {folder}/")
    if failed:
        raise SystemExit(f"{len(failed)} failed: {', '.join(failed)}. Run the same command to retry them")


if __name__ == "__main__":
    main()
