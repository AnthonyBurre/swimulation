# Guide

The details behind the [README](../README.md).

## Reading the cards and lineages pages

Each card is one species. A typed label in the top-left corner describes the
run: its name, its seeds, how long it ran, the world, the population limits,
the food and how fast it regrows, feeding, what brains cost, learning, and
every setting that differs from the default,
written the way `sim.run --set` takes it. Opposite it is the species: its share
of the population, its rank, its median generation and its diet: herbivore, omnivore or carnivore, by the
share of its members' lifetime energy that came from prey (under 20%, between,
over 80%). Below that are its nervous
system (the retina grid and named body senses along the top, hidden neurons,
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
is nearest all the others'.

Runs also keep a birth log (every swimmer's parent, birth and death), so each
run gets a lineages page, `<run>-lineages.svg`, to lead its species cards. It is
as tall as a card but wider, with two views on one time axis. On the left, the
ancestry of everyone alive at the end, traced back to the random newcomers the
run started with and coloured by species to match the cards. On the right, the
whole population at each tick, stacked by line: each species with the relatives
that died out along the way, the stock they share, the largest lines that died
out (lettered, and marked on the tree where they split off), and the
newcomers whose whole line died out.
The page carries a short glossary: newcomer, founder, line, species, common
stock, extinct line.

## The viewer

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
  - The eye is drawn as a "retina" of shadows, a grid of sensors (bottom
    row looks down, left column looks left), plus five body senses. The stats above show the swimmer's eye: its field of view and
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

## Long runs and experiments

**Headless** (long runs, bigger machines), with any setting overridden:

```bash
uv run python -m sim.run --ticks 500000 --save runs/eco.npz \
    --set ecology.capacity=600 --set brain.max_hidden=64 --set brain.plasticity=oja
uv run python -m sim.server --load runs/eco.npz     # watch the result
```

**Experiments** (does a setting change what evolves?): every condition with every
seed, several runs at a time:

```bash
uv run python -m sim.experiment plasticity --vary brain.plasticity=none,oja --seeds 4
```

`--vary` lists the values to compare; repeat it to cross settings. To test changes
one at a time against a default baseline, give each its own `--arm` instead:
`--arm living:world.food_growth=living`. `--set` fixes
a setting in every condition. The results go to `runs/exp/<name>/`: a save and a log
per run, `results.csv` with a row per run, and `summary.md` with the mean and spread
of each condition, how many of its runs took off, and how it differs from the first
condition. If you stop it, the same command carries on, starting any unfinished runs
again. Seeds change the swimmers' random draws but not the world layout, which has
its own setting, `world.seed`.

## How much the world can feed

Plankton regrowth (`world.food_regrow`, 0.002 by default) sets how many swimmers the world can
feed. That number grows as they evolve to live on less. In four default worlds, 150,000 ticks
ended with 73, 196, 312 and 314 swimmers on plankton only, and 67 to 92 with open feeding. Once a
world is at the limit (`ecology.capacity`), births wait for deaths. To feed fewer swimmers, lower
regrowth rather than the energy per plankton (`world.food_energy`), which leaves newcomers too
little to get started on.

## The world

- **Daylight** (`world.day_length`): light limits sight. It is brightest at noon, fades with
  depth, and is the same at dawn and dusk; at midnight only moonlight is left, and swimmers see
  about a third as far near the surface and an eighth as far at the bottom. Nothing tells them
  how bright it is.
- **Two kinds of plankton** (`world.animal_share`): 30% of the plankton is animals, like
  copepods, and the rest algae. An animal is bigger and holds twice an alga's energy. The viewer
  draws algae green and animals orange, and richer plankton bigger.
- **Daily rise and fall** (`world.day_rise`): the two kinds go opposite ways, as in real water.
  Algae store energy in the light and sink, so they are high at noon and richest at dusk; animals
  hide in the depths by day and feed at the surface by night, so they are high at midnight and
  richest at dawn. `world.day_sinking` and `world.day_rising` set what each is worth at its richest
  and leanest; 1.6 and 0.4 keep the average at the energy per plankton. Set `world.day_rise=0` for
  plankton that stays put and is worth the same all day.
- **The bloom** (`world.food_patches`, `world.patch_fraction`): half of new plankton appears in
  one rich spot, and the rest anywhere.
- **Living plankton** (`world.food_growth=living`, off by default): new plankton grows beside the
  plankton already there, until the water around it is crowded. Grazed water thins out and
  refills from its edges, so what the swimmers eat now decides where the food will be. A few
  arrive from outside, so it can recover from being grazed out. It has no blooms.
- **Open feeding** (`predation.enabled`, off by default): swimmers can also eat others they
  outweigh 1.3 to 1.

## How a swimmer works

| stage | module | what happens each tick |
|---|---|---|
| senses | `sim/senses.py` | 7×3 grid of vision cones, each reporting only how dark a shadow falls on it. The eye adapts to the light around it, so open water reads 0 by day and by night, and whatever is in view casts a shadow, fading with distance. Nothing gives distance, size or what a thing is. Plus 5 body senses (energy, speed, pitch, altitude, climb) = 26 inputs. An inherited eye gene sets the field of view, cone width and sight range |
| brain | `sim/brain.py` | `hidden = tanh(inputs·W_ih + prev_hidden·W_hh + b)`, `motors = tanh(hidden·W_ho + inputs·W_io + b)`. Optional Oja plasticity rewires `W_ih` (and optionally `W_hh`) during life |
| body | `sim/world.py` | thrust accelerates along the facing direction (less for heavier bodies); a silent or inhibited thrust motor means drifting, yaw/pitch turn with some momentum, and swimming and turning both cost energy (effort squared); drag pulls velocity toward the local current; eating plankton (and, with open feeding, swimmers you outweigh 1.3 to 1), metabolism and swim cost ∝ mass (`body.metabolic_exp`), collisions, starvation |
| life cycle | `sim/ecology.py` | the cost of thinking, death by old age, reproduction with mutation, random newcomers if the population drops too low |

**Genomes** (`sim/genome.py`) describe a network with up to `max_hidden` hidden
neurons. Masks record which neurons and which connections exist. Mutation
perturbs weights and can add or remove connections and hidden neurons
(NEAT-like, but with a fixed upper size so the population stays vectorized).
Random newcomers start with anywhere from 0 to 20 hidden neurons
(`brain.init_hidden_min`, `brain.init_hidden`), so the world picks the starting brain size.
They also start with an urge to swim (`brain.swim_urge`), a resting level on the thrust motor
that evolution can keep, strengthen or turn into drifting.
What a brain learns during its life via plasticity is not inherited. One more
gene sets **energy capacity** (fat storage), and an **eye** gene works like a
lens's focal length: it scales the field of view and cone width together, so an
eye can evolve wide-angle (sees all around, not far) or telephoto (a narrow
view that reaches farther). Mass = lean body + fat storage +
hidden neurons, relative to a standard newcomer; size, metabolism, speed and
who can eat whom all follow from it.

**Cost of thinking.** Each time a swimmer thinks, every sensory, hidden and motor neuron that
fires costs the same amount of energy (`ecology.fire_cost`). Sensory neurons that report nothing
or connect to nothing are free, and hidden neurons also add weight. How often a swimmer thinks is
inherited, from every tick to once in 16 (`brain.think_max`); between thoughts it keeps swimming
the way it last decided to.

## Layout

```
sim/config.py    every setting, grouped (world, body, predation, senses, brain, mutation, ecology); drives the settings UI
sim/world.py     physical world: water, seafloor, boulders, currents, plankton, bodies
sim/senses.py    perception: vision cones (shadows, eye gene) + body senses -> inputs
sim/genome.py    genotypes: masked weights, random creation, inheritance, structural mutation
sim/brain.py     phenotypes: running networks, plasticity, inspection
sim/ecology.py   open-ended life cycle tying it together; stats; save/load
sim/server.py    stdlib HTTP + Server-Sent Events; sim runs in its own thread
sim/run.py       headless CLI
sim/experiment.py  conditions × seeds in parallel, with a summary table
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
  `world.n_food`. Vision takes most of the time. It checks the distance from every
  swimmer to everything else, then works out sensor cones only for what is in
  sight, so crowded water and long sight ranges are what slow it down.
- **Bigger brains:** `brain.max_hidden` sets the ceiling; `ecology.fire_cost`
  and `body.neuron_mass` help decide whether evolution uses it.
- **Sharper senses:** more `senses.rays_h` / `rays_v` with a narrower `cone_deg`.
  The eye gene already lets evolution trade field of view against reach;
  `senses.eye_min` / `eye_max` bound it and `senses.zoom_range_exp` sets how
  much farther a narrow eye sees.
