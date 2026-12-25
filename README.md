# Swimulation

Swimmers with small neural networks evolve in a 3D ocean. No fitness function, no
generations: eat enough and you have a mutated child, run out of energy and you die.

**Lineages.** Everyone alive at the end of a run, traced back to one random newcomer.
Left: plankton is the only food. Right: swimmers can also eat anything they outweigh
1.3 to 1.

<p>
<img src="docs/specimens/plankton-seed0-lineages.svg" width="49%" alt="Lineages page: plankton only, seed 0">
<img src="docs/specimens/open-seed0-lineages.svg" width="49%" alt="Lineages page: open feeding, seed 0">
</p>

**Species.** The two most common from each run, body and brain, all to one scale. Top:
plankton only. Bottom: open feeding.

<p>
<img src="docs/specimens/plankton-seed0-1.svg" width="49%" alt="Specimen card: plankton only, seed 0, species 1">
<img src="docs/specimens/plankton-seed0-2.svg" width="49%" alt="Specimen card: plankton only, seed 0, species 2">
<img src="docs/specimens/open-seed0-1.svg" width="49%" alt="Specimen card: open feeding, seed 0, species 1">
<img src="docs/specimens/open-seed0-2.svg" width="49%" alt="Specimen card: open feeding, seed 0, species 2">
</p>

<details>
<summary>More: extinct lines drawn as fossils, and a second pair of runs</summary>

<p>
<img src="docs/specimens/plankton-seed0-fossil.svg" width="49%" alt="Fossil card: plankton only, seed 0, largest extinct line">
<img src="docs/specimens/open-seed0-fossil.svg" width="49%" alt="Fossil card: open feeding, seed 0, largest extinct line">
</p>

Seed 1:

<p>
<img src="docs/specimens/plankton-seed1-lineages.svg" width="49%" alt="Lineages page: plankton only, seed 1">
<img src="docs/specimens/open-seed1-lineages.svg" width="49%" alt="Lineages page: open feeding, seed 1">
<img src="docs/specimens/plankton-seed1-1.svg" width="49%" alt="Specimen card: plankton only, seed 1, species 1">
<img src="docs/specimens/plankton-seed1-2.svg" width="49%" alt="Specimen card: plankton only, seed 1, species 2">
<img src="docs/specimens/open-seed1-1.svg" width="49%" alt="Specimen card: open feeding, seed 1, species 1">
<img src="docs/specimens/open-seed1-2.svg" width="49%" alt="Specimen card: open feeding, seed 1, species 2">
<img src="docs/specimens/plankton-seed1-fossil.svg" width="49%" alt="Fossil card: plankton only, seed 1, largest extinct line">
<img src="docs/specimens/open-seed1-fossil.svg" width="49%" alt="Fossil card: open feeding, seed 1, largest extinct line">
</p>
</details>

## What evolved

Four runs of 150,000 ticks, two under each feeding rule. They, and the drawings above, are from an
earlier version of the world, with an easier eye and one kind of plankton:

- **Bodies follow the food.** On plankton only, swimmers shrank to about 0.75 of their
  starting mass. When they could eat each other, they grew to about 1.7.
- **Herbivores won.** Nearly every species lives on plankton, even when about 50,000
  swimmers were eaten in one run. One small species became an omnivore, with 20% of its
  energy from prey.
- **Brains got small.** Neurons cost energy, and most swimmers lost all 20 of their
  hidden ones, steering straight from senses to motors.

## Run it

```bash
uv sync
uv run python -m sim.server            # open http://localhost:8765
```

![The viewer: a population from an open-feeding run, with one swimmer's live brain open](docs/viewer.jpg)

Click a swimmer to see what it senses and watch its brain work. For long runs, skip the
viewer, then draw cards from the result:

```bash
uv run python -m sim.run --ticks 150000 --save runs/eco.npz --set predation.enabled=true
uv run python -m sim.specimens runs/eco.npz --per-run 2 --out-dir runs/cards
```

## How it works

- **Senses:** a 7×3 grid of vision cones, each reporting only how dark a
  shadow falls on it, plus energy, speed, pitch, altitude and climb. Food and other swimmers are
  just shadows.
- **Brain:** a small recurrent network that drives thrust, yaw and pitch. Every neuron
  that fires costs energy.
- **Genes:** the wiring, body size, and an eye that trades a wide view for a long one.
  Children inherit a mutated copy.

The [guide](docs/guide.md) covers how to read the cards, the viewer, every kind of
setting, experiments and the code layout.
