# sim — an open-ended 3D artificial-life sandbox

Swimmers with small, evolvable neural networks live in a 3D body of water over an
uneven seafloor with boulders. They swim with three motor outputs (thrust, yaw
rate, pitch rate) against drag and drifting eddy currents, and they eat plankton
that drifts and regrows in blooms.

There is no fitness function and there are no generations. A swimmer that
gathers enough energy has a child whose genome is a mutated copy of its own;
one that runs out of energy, or grows too old, dies. Brains cost energy per
neuron and per connection, so network size and shape are under selection too.
Body size is inherited as well: a heavier swimmer stores more energy but burns
more and swims slower, and with carnivory on it can eat anything it outweighs 1.3 to 1.

Only dependency: numpy.

## Specimens

From a naturalist's notebook: the commonest species in four 150,000-tick runs,
standing to one scale with their brains laid open beneath. Every run began
with random 20-neuron brains; with brains costly and food limited, each
population settled on its own much smaller design, down to pure reflexes with
no hidden neurons at all. The two on the right come from seas with carnivory
on: there, being 1.3× heavier than a neighbour means you can eat it, and
body size more than doubled in an arms race, while the plankton-eaters of
peaceful seas grew smaller than they started.

![Specimens of the Swimulation](docs/specimens/journal.svg)

Draw a page from your own saved runs (most numerous species first):

```bash
uv run python -m sim.specimens runs/*.npz --per-run 2 --out docs/specimens/journal.svg
```

## Run it

```bash
uv sync
uv run python -m sim.server            # open http://localhost:8765
```

**Viewer**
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
  - Inputs are drawn as "retinas" (food, swimmer, obstacle, and size: orange
    for a heavier swimmer, blue for a lighter one), each a grid of sensors
    (bottom row looks down, left column looks left), plus five body senses.
  - Then come the hidden neurons (curved arcs are recurrent connections) and
    the three motors.
  - **Signal flow** colours edges by weight × current source activity, which is
    what's driving behaviour right now. **Weights** shows raw strength.
  - Hover any node for details.
- **Settings panel:** every setting in `sim/config.py`, generated from the code.
  **LIVE** settings apply instantly. The others are held until you press
  **Restart**.
- **Turbo** runs as fast as the CPU allows. **Save** writes the living genomes
  and all settings to `runs/`.

**Headless** (long runs, bigger machines), with any setting overridden:

```bash
uv run python -m sim.run --ticks 500000 --save runs/eco.npz \
    --set ecology.capacity=600 --set brain.max_hidden=64 --set brain.plasticity=oja
uv run python -m sim.server --load runs/eco.npz     # watch the result
```

## How a swimmer works

| stage | module | what happens each tick |
|---|---|---|
| senses | `sim/senses.py` | 7×3 grid of vision cones × 3 channels (nearest food / swimmer / obstacle, as closeness 0–1; rocks, walls, floor and surface are all obstacles), plus a size channel (how heavy the seen swimmer is relative to me), + 5 body senses (energy, speed, pitch, altitude, climb) = 89 inputs |
| brain | `sim/brain.py` | `hidden = act(inputs·W_ih + prev_hidden·W_hh + b)`, `motors = tanh(hidden·W_ho + inputs·W_io + b)`. Optional Oja plasticity rewires `W_ih` (and optionally `W_hh`) during life |
| body | `sim/world.py` | thrust accelerates along the facing direction (less for heavier bodies), yaw/pitch turn; drag pulls velocity toward the local current; eating plankton (and, with carnivory on, swimmers you outweigh 1.3 to 1), metabolism ∝ mass^0.75, collisions, starvation |
| life cycle | `sim/ecology.py` | brain upkeep cost, death by old age, reproduction with mutation, random newcomers if the population drops too low |

**Genomes** (`sim/genome.py`) describe a network with up to `max_hidden` hidden
neurons. Masks record which neurons and which connections exist. Mutation
perturbs weights and can add or remove connections and hidden neurons
(NEAT-like, but with a fixed upper size so the population stays vectorized).
What a brain learns during its life via plasticity is not inherited. One more
gene sets **energy capacity** (fat storage). Mass = lean body + fat storage +
hidden neurons, relative to a standard newcomer; size, metabolism, speed and
who can eat whom all follow from it.

## Layout

```
sim/config.py    every setting, grouped (world, body, predation, senses, brain, mutation, ecology); drives the settings UI
sim/world.py     physical world: water, seafloor, boulders, currents, plankton, bodies
sim/senses.py    perception: vision cones + boundary rays + body senses -> input vector
sim/genome.py    genotypes: masked weights, random creation, inheritance, structural mutation
sim/brain.py     phenotypes: running networks, activations, plasticity, inspection
sim/ecology.py   open-ended life cycle tying it together; stats; save/load
sim/server.py    stdlib HTTP + Server-Sent Events; sim runs in its own thread
sim/run.py       headless CLI
sim/specimens.py specimen journal page (SVG) of the most common species in saved runs
web/app.js       3D scene, stream, picking          web/panel.js      run controls, stats, chart
web/layout.js    open/close/dock the panels
web/inspector.js brain visualisation                web/settings.js   schema-driven settings form
```

To add a setting, declare it with `knob(...)` in `sim/config.py` and read it
where it is used; it appears in the settings panel and in `--set`
automatically. Mark it `live=True` only if the code reads it every tick.

## Scaling up on a bigger machine

- **Population / world:** `ecology.capacity`, `world.size`, `world.depth`,
  `world.n_food`. Sensing is O(swimmers × sensors × objects). At 160 swimmers
  this laptop runs about 70 ticks/s, so beyond a few hundred add a spatial grid
  in `senses.py`.
- **Bigger brains:** `brain.max_hidden` sets the ceiling; `ecology.neuron_cost`
  and `connection_cost` decide whether evolution actually uses it.
- **Sharper senses:** more `senses.rays_h` / `rays_v` with a narrower `cone_deg`.
- **Directions to try:** sexual reproduction (crossover between masked genomes),
  seasonal or migrating blooms, a "smell" gradient channel, curiosity-style
  intrinsic signals for plasticity, tracking species over time (the specimen
  journal already groups swimmers by genome distance).
