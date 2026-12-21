# Swimulation

Swimmers with small, evolvable neural networks live in a 3D body of water over an
uneven seafloor with boulders. They swim with three motor outputs (thrust, yaw
rate, pitch rate) against drag and drifting eddy currents, and they eat plankton
that drifts and regrows in blooms.

There is no fitness function and there are no generations. A swimmer that
gathers enough energy has a child whose genome is a mutated copy of its own;
one that runs out of energy, or grows too old, dies. Brains cost energy per
neuron and per connection, so network size and shape are under selection too.
Body size is inherited as well: a heavier swimmer stores more energy but burns
more and swims slower, and with open feeding on it can eat anything it outweighs 1.3 to 1.

Only dependency: numpy.

## Specimens

Four 150,000-tick runs: plankton only and open feeding, each with seeds 0 and 1.
Plankton only means plankton is the only food. Open feeding means a swimmer can
also eat any swimmer it outweighs 1.3 to 1. Every run
began with random newcomers carrying 20-neuron brains and body mass 1. Brains
cost energy, and almost every swimmer alive at the end has lost all of its hidden
neurons. Body size went opposite ways. On plankton only the swimmers shrank to
a mass of about 0.75. With open feeding, where being bigger than a neighbour means
you can eat it, they grew to about 1.7. Open feeding also sped evolution up
with seed 0: about 50,000 swimmers were eaten, and turnover reached 545
generations, against 151 on plankton only. Yet eating other swimmers stayed a
sideline. All 3 species in the seed-0 open-feeding run are still herbivores,
getting 8% or less of their lifetime energy from prey. With seed 1, 32 of its
33 species are herbivores; the exception is a small one of 11 swimmers that gets
20% from prey, just over the line into omnivore. Across the whole population,
prey was 6% of lifetime energy for seed 0 and 2% for seed 1. Our guess is that the bigger bodies are more about
not being eaten than about eating.

In every run, one newcomer is the ancestor of everyone alive at the end. With the
same seed it is the same newcomer under either feeding rule: tick 6,053
for seed 0 and tick 15,955 for seed 1. The two runs match tick for tick until
a swimmer is first eaten. The lineages pages below are for seed 0, plankton only
on the left and open feeding on the right.

<p>
<img src="docs/specimens/plankton-seed0-lineages.svg" width="49%" alt="Lineages page: plankton-seed0">
<img src="docs/specimens/open-seed0-lineages.svg" width="49%" alt="Lineages page: open-seed0">
</p>

The two most common species of each seed-0 run, all drawn to one scale: plankton
only in the top row, open feeding in the bottom row.

<p>
<img src="docs/specimens/plankton-seed0-1.svg" width="49%" alt="Specimen card: plankton-seed0, species 1">
<img src="docs/specimens/plankton-seed0-2.svg" width="49%" alt="Specimen card: plankton-seed0, species 2">
<img src="docs/specimens/open-seed0-1.svg" width="49%" alt="Specimen card: open-seed0, species 1">
<img src="docs/specimens/open-seed0-2.svg" width="49%" alt="Specimen card: open-seed0, species 2">
</p>

Each run's largest line that died out, drawn as a fossil: the birth log keeps every
swimmer's body (hidden-neuron count, fat store, eye) but not its wiring, so the card
shows its body and its neurons, without connections. Plankton only on the left, open feeding on the right.

<p>
<img src="docs/specimens/plankton-seed0-fossil.svg" width="49%" alt="Fossil card: plankton-seed0, largest extinct line">
<img src="docs/specimens/open-seed0-fossil.svg" width="49%" alt="Fossil card: open-seed0, largest extinct line">
</p>

<details>
<summary>Seed 1: lineages pages, the two most common species, and the largest extinct line</summary>

<p>
<img src="docs/specimens/plankton-seed1-lineages.svg" width="49%" alt="Lineages page: plankton-seed1">
<img src="docs/specimens/open-seed1-lineages.svg" width="49%" alt="Lineages page: open-seed1">
</p>
<p>
<img src="docs/specimens/plankton-seed1-1.svg" width="49%" alt="Specimen card: plankton-seed1, species 1">
<img src="docs/specimens/plankton-seed1-2.svg" width="49%" alt="Specimen card: plankton-seed1, species 2">
<img src="docs/specimens/open-seed1-1.svg" width="49%" alt="Specimen card: open-seed1, species 1">
<img src="docs/specimens/open-seed1-2.svg" width="49%" alt="Specimen card: open-seed1, species 2">
</p>
<p>
<img src="docs/specimens/plankton-seed1-fossil.svg" width="49%" alt="Fossil card: plankton-seed1, largest extinct line">
<img src="docs/specimens/open-seed1-fossil.svg" width="49%" alt="Fossil card: open-seed1, largest extinct line">
</p>
</details>

Each card is one species. A typed label in the top-left corner describes the
run: its name, its seeds, how long it ran, the world, the population limits,
the food and how fast it regrows, feeding, what brains cost, learning, and
every setting that differs from the default,
written the way `sim.run --set` takes it. Opposite it is the species: its share
of the population, its rank, its median generation and its diet: herbivore, omnivore or carnivore, by the
share of its members' lifetime energy that came from prey (under 20%, between,
over 80%). Below that are its nervous
system (retina grids and named body senses along the top, hidden neurons,
motors; sepia connections excite, indigo inhibit) with a key straight
underneath, and then its body, with notes on its eye, fat store and mass, over a scale
bar in world units that is the same on every card.

Species are drawn from the family tree, not from how alike swimmers look:
swimmers have one parent and never interbreed, so ancestry is what ties them
together. Each run's tree is cut across at one tick, a third of the way back
from the end to the common ancestor of everyone alive (`--species-cut TICK`
sets it yourself). Every line crossing the cut, with all its living
descendants, is one species, numbered by size and named on its card by that
ancestor's id and birth tick. The cut is measured on each run's own tree
because runs breed at very different speeds. A run whose tree has a few deep
splits gives a few large species. One that kept branching evenly gives many
small ones. The card draws the species' typical member, the one whose wiring
is nearest all the others'. Runs saved before the birth log fall back to
grouping by alike wiring.

Runs also keep a birth log (every swimmer's parent, birth and death), so each
run gets a lineages page, `<run>-lineages.svg`, to lead its species cards. It is
as tall as a card but wider, with two views on one time axis. On the left, the
ancestry of everyone alive at the end, traced back to the random newcomers the
run started with and coloured by species to match the cards. On the right, the
whole population at each tick, stacked by line: each species with the relatives
that died out along the way, the stock they share, the largest lines that died
out (lettered, and marked on the tree where they split off), and the
newcomers whose whole line died out. Runs saved before the birth log existed get cards but no
lineages page; runs saved before deaths were logged get the ancestry only.
The page carries a short glossary: newcomer, founder, line, species, common
stock, extinct line.

Make cards from your own saved runs, one SVG per species:

```bash
uv run python -m sim.specimens runs/*.npz --per-run 2 --out-dir docs/specimens
```

Cards share a scale, so any of them can be set side by side to compare sizes.

## Run it

```bash
uv sync
uv run python -m sim.server            # open http://localhost:8765
```

**Viewer**

![The viewer: a population from an open-feeding run, with one swimmer's live brain open](docs/viewer.jpg)

- Swimmers are drawn at their true size; brighter means more stored energy.
- Drag to orbit and scroll to zoom. Click a swimmer to see its 21 sensor
  directions (green = food, orange = swimmer, red = obstacle: rock, wall, floor or
  surface, grey = nothing) and a dashed line down to the seafloor.
  **Follow camera** rides along.
- **Panels:** the toolbar's **Ecosystem** (`E`), **Swimmer** (`W`) and
  **Settings** (`S`) buttons open and close each panel on its own, in any
  combination. Panels in the same column share its height; ⇤ / ⇥ in a panel's
  header moves it to the other side, and ↺ resets the layout. The arrangement
  is remembered in your browser. Clicking a swimmer opens the Swimmer panel.
- **Swimmer panel:** the selected swimmer's stats and its live network.
  - Inputs are drawn as two "retinas" (closeness, and size: orange for
    something bigger than the swimmer, blue for something smaller), each a
    grid of sensors (bottom row looks down, left column looks left), plus five
    body senses. The stats above show the swimmer's eye: its field of view and
    how far it sees.
  - Then come the hidden neurons (curved arcs are recurrent connections) and
    the three motors.
  - **Signal flow** colours edges by weight × current source activity, which is
    what's driving behaviour right now. **Weights** shows raw strength.
  - Hover any node for details.
- **Settings panel:** every setting in `sim/config.py`, generated from the code.
  **LIVE** settings apply instantly. The others are held until you press
  **Restart**.
- **Turbo** runs as fast as the CPU allows. **Save** writes the living genomes,
  all settings and the birth log to `runs/<name>-t<tick>.npz`.

Every run gets a short random name (like `k7q2mz`) when it starts, shown in the
Ecosystem panel and kept when a saved run is loaded; `sim.run --name` sets your
own. The seed is a separate setting, not a count of runs: it seeds the run's random
draws (the world layout has its own, `world.seed`).

**Headless** (long runs, bigger machines), with any setting overridden:

```bash
uv run python -m sim.run --ticks 500000 --save runs/eco.npz \
    --set ecology.capacity=600 --set brain.max_hidden=64 --set brain.plasticity=oja
uv run python -m sim.server --load runs/eco.npz     # watch the result
```

## How a swimmer works

| stage | module | what happens each tick |
|---|---|---|
| senses | `sim/senses.py` | 7×3 grid of vision cones × 2 channels about the nearest thing in each cone: closeness (0–1) and size relative to me (−1 much smaller … 0 my size … +1 much bigger). Plankton reads as tiny; rocks, walls, floor and surface read as +1. Nothing labels food or swimmers: what each size means is up to evolution. Plus 5 body senses (energy, speed, pitch, altitude, climb) = 47 inputs. An inherited eye gene sets the field of view, cone width and sight range |
| brain | `sim/brain.py` | `hidden = act(inputs·W_ih + prev_hidden·W_hh + b)`, `motors = tanh(hidden·W_ho + inputs·W_io + b)`. Optional Oja plasticity rewires `W_ih` (and optionally `W_hh`) during life |
| body | `sim/world.py` | thrust accelerates along the facing direction (less for heavier bodies), yaw/pitch turn; drag pulls velocity toward the local current; eating plankton (and, with open feeding, swimmers you outweigh 1.3 to 1), metabolism ∝ mass^0.75, collisions, starvation |
| life cycle | `sim/ecology.py` | brain upkeep cost, death by old age, reproduction with mutation, random newcomers if the population drops too low |

**Genomes** (`sim/genome.py`) describe a network with up to `max_hidden` hidden
neurons. Masks record which neurons and which connections exist. Mutation
perturbs weights and can add or remove connections and hidden neurons
(NEAT-like, but with a fixed upper size so the population stays vectorized).
What a brain learns during its life via plasticity is not inherited. One more
gene sets **energy capacity** (fat storage), and an **eye** gene works like a
lens's focal length: it scales the field of view and cone width together, so an
eye can evolve wide-angle (sees all around, not far) or telephoto (a narrow
view that reaches farther). Mass = lean body + fat storage +
hidden neurons, relative to a standard newcomer; size, metabolism, speed and
who can eat whom all follow from it.

## Layout

```
sim/config.py    every setting, grouped (world, body, predation, senses, brain, mutation, ecology); drives the settings UI
sim/world.py     physical world: water, seafloor, boulders, currents, plankton, bodies
sim/senses.py    perception: vision cones (closeness + size, eye gene) + body senses -> inputs
sim/genome.py    genotypes: masked weights, random creation, inheritance, structural mutation
sim/brain.py     phenotypes: running networks, activations, plasticity, inspection
sim/ecology.py   open-ended life cycle tying it together; stats; save/load
sim/server.py    stdlib HTTP + Server-Sent Events; sim runs in its own thread
sim/run.py       headless CLI
sim/phylogeny.py ancestry and population-by-line from a run's birth log
sim/specimens.py specimen cards (one SVG per species) and a lineages page per run, from saved runs
web/app.js       3D scene, stream, picking          web/panel.js      run controls, stats, chart
web/layout.js    open/close/dock the panels
web/inspector.js brain visualisation                web/settings.js   schema-driven settings form
```

To add a setting, declare it with `knob(...)` in `sim/config.py` and read it
where it is used; it appears in the settings panel and in `--set`
automatically. Mark it `live=True` only if the code reads it every tick.

## Bigger runs

- **Population / world:** `ecology.capacity`, `world.size`, `world.depth`,
  `world.n_food`. Sensing costs O(swimmers × sensors × objects), so ticks slow
  down as the population grows.
- **Bigger brains:** `brain.max_hidden` sets the ceiling; `ecology.neuron_cost`
  and `connection_cost` decide whether evolution actually uses it.
- **Sharper senses:** more `senses.rays_h` / `rays_v` with a narrower `cone_deg`.
  The eye gene already lets evolution trade field of view against reach;
  `senses.eye_min` / `eye_max` bound it and `senses.zoom_range_exp` sets how
  much farther a narrow eye sees.
