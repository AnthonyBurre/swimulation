"""Headless run (no viewer), for long runs or a bigger machine.

    uv run python -m sim.run --ticks 200000 --save runs/eco.npz
    uv run python -m sim.server --load runs/eco.npz        # then watch it

Any setting can be overridden: --set brain.max_hidden=64 --set world.n_food=800
"""

import argparse
import time
from pathlib import Path

from .config import SimConfig, apply
from .ecology import Ecosystem


def parse_overrides(pairs):
    return dict(p.split("=", 1) for p in pairs or [])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ticks", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", help="name for the run (default: a random one like k7q2mz); a loaded run keeps "
                                  "its own unless this is given")
    p.add_argument("--set", action="append", metavar="GROUP.FIELD=VALUE")
    p.add_argument("--load")
    p.add_argument("--save")
    p.add_argument("--log-every", type=int, default=5000)
    a = p.parse_args()

    if a.load:
        eco = Ecosystem.load(a.load)
        apply(eco.cfg, parse_overrides(a.set), live_only=True)
        eco.name = a.name or eco.name
    else:
        cfg = SimConfig(seed=a.seed)
        apply(cfg, parse_overrides(a.set))
        eco = Ecosystem(cfg, a.name)
    t0 = time.perf_counter()
    for i in range(1, a.ticks + 1):
        eco.step()
        if i % a.log_every == 0 or i == a.ticks:
            rate = i / (time.perf_counter() - t0)
            print(f"[{i:>8} ticks | {rate:5.0f}/s] {eco.status()}", flush=True)
            if a.save:
                Path(a.save).parent.mkdir(parents=True, exist_ok=True)
                eco.save(a.save)


if __name__ == "__main__":
    main()
