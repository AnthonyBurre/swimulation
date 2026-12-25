"""Every tunable setting, grouped by the part of the system it controls.

Fields declared with `knob(...)` show up in the viewer's settings panel.
`live=True` knobs take effect immediately on a running ecosystem; the rest
need a restart (they change array sizes, layout or network structure).
"""

from dataclasses import asdict, dataclass, field, fields


def knob(default, label, *, lo=None, hi=None, step=None, choices=None, live=False, help=""):
    return field(default=default, metadata=dict(label=label, lo=lo, hi=hi, step=step,
                                                choices=choices, live=live, help=help))


@dataclass
class WorldConfig:
    """The water box, its physics, and the plankton."""
    seed: int = knob(0, "World layout seed", lo=0, hi=9999, step=1,
                     help="Seeds the seafloor shape, boulder placement, bloom locations and currents. "
                          "Same seed = same world layout")
    size: float = knob(100.0, "Width (x and z)", lo=40, hi=400, step=10,
                       help="Horizontal extent of the water box in both directions. Larger worlds dilute "
                            "food and swimmers, making encounters rarer")
    depth: float = knob(60.0, "Water depth", lo=10, hi=150, step=2,
                        help="Distance from the surface down to the average seafloor height")
    floor_amp: float = knob(6.0, "Seafloor relief", lo=0, hi=20, step=0.5,
                            help="Height of seafloor hills and valleys. 0 gives a flat floor")
    terrain_res: int = 64
    n_obstacles: int = knob(14, "Boulders", lo=0, hi=60, step=1,
                            help="Number of spherical rocks resting on the seafloor. Swimmers bounce off them "
                                 "and see them as shadows")
    drag: float = knob(0.12, "Water drag", lo=0.02, hi=0.5, step=0.01, live=True,
                       help="Fraction of velocity (relative to the water) lost per tick. Higher drag means "
                            "slower top speed and quicker stops")
    thrust_accel: float = knob(0.06, "Thrust", lo=0.01, hi=0.3, step=0.005, live=True,
                               help="Acceleration at full thrust. Top swim speed = thrust / drag")
    current: float = knob(0.04, "Current strength", lo=0, hi=0.3, step=0.005, live=True,
                          help="Speed of the swirling eddy currents that carry swimmers and plankton. "
                               "0 gives still water")
    current_scale: float = knob(45.0, "Eddy size", lo=10, hi=200, step=5,
                                help="Typical diameter of a current eddy. Small = choppy, large = broad flows")
    current_drift: float = knob(0.0004, "Eddy drift speed", lo=0, hi=0.01, step=0.0001, live=True,
                                help="How fast the current pattern itself changes over time. 0 freezes it")
    n_food: int = knob(1600, "Plankton slots", lo=10, hi=3000, step=10,
                       help="Maximum number of plankton that can exist at once")
    food_regrow: float = knob(0.002, "Plankton regrowth", lo=0, hi=0.1, step=0.001, live=True,
                              help="Per-tick chance an eaten plankton reappears. Together with energy per "
                                   "plankton this sets how many swimmers the world can feed")
    food_growth: str = knob("fixed", "Plankton supply", choices=["fixed", "living"], live=True,
                            help="fixed: eaten plankton reappears at a set rate, in the blooms or anywhere, however "
                                 "hard the water was grazed. living: plankton grows from the plankton around it, so "
                                 "grazed patches thin out and ungrazed ones spread")
    food_bud: float = knob(0.1, "Living: growth rate", lo=0, hi=0.2, step=0.002, live=True,
                           help="Per-tick chance that a plankton with room around it produces another. "
                                "Only used when plankton supply is living")
    food_bud_spread: float = knob(6.0, "Living: spread", lo=0.5, hi=30, step=0.5, live=True,
                                  help="How far from its parent new plankton lands. Small = dense patches that "
                                       "creep; large = thin, even cover. Only used when plankton supply is living")
    food_crowd: int = knob(4, "Living: crowding limit", lo=1, hi=100, step=1, live=True,
                           help="A plankton with this many others within 20 units stops producing more. "
                                "Only used when plankton supply is living")
    food_arrivals: float = knob(0.05, "Living: arrivals from outside", lo=0, hi=5, step=0.01, live=True,
                                help="New plankton drifting in anywhere, per tick on average. Lets it recover after "
                                     "being grazed out. Only used when plankton supply is living")
    crowd_radius: float = 20.0
    food_patches: int = knob(1, "Plankton blooms", lo=0, hi=30, step=1,
                             help="Number of bloom centres where plankton regrows. 0 spreads it evenly")
    patch_spread: float = knob(5.0, "Bloom spread", lo=1, hi=30, step=0.5,
                               help="Radius of each bloom. Small = tight, rich clumps worth searching for")
    patch_fraction: float = knob(0.5, "Fraction in blooms", lo=0, hi=1, step=0.05, live=True,
                                 help="Share of regrowing plankton that appears in blooms; the rest appears "
                                      "anywhere in the water")
    food_energy: float = knob(20.0, "Energy per plankton", lo=1, hi=200, step=1, live=True,
                              help="Energy a swimmer gains from eating one plankton")
    animal_share: float = knob(0.3, "Animal plankton share", lo=0, hi=1, step=0.05,
                               help="Share of the plankton that is animals, like copepods; the rest is algae. An "
                                    "animal is bigger and holds twice an alga's energy, with the average kept at the "
                                    "energy per plankton")
    day_rise: float = knob(0.6, "Daily rise and fall", lo=0, hi=0.95, step=0.05, live=True,
                           help="Plankton rises and sinks once a day: algae are high at noon, animals at midnight. "
                                "This is how far plankton in mid-water travels, as a fraction of the depth; plankton "
                                "near the surface or the bottom moves less. 0: it stays put, and its energy doesn't "
                                "change with the time of day")
    day_length: int = knob(1000, "Day length (ticks)", lo=100, hi=20000, step=100, live=True,
                           help="Ticks for the light to come and go once, and for plankton to rise and sink")
    day_sinking: float = knob(1.6, "Energy at its richest (×)", lo=0, hi=5, step=0.1, live=True,
                              help="What plankton is worth at its best time of day, as a multiple of its usual "
                                   "energy: dusk for algae, which store energy all day, and dawn for animals, which "
                                   "feed all night. Swimmers can't see this directly. Only matters when daily rise "
                                   "and fall is above 0")
    day_rising: float = knob(0.4, "Energy at its leanest (×)", lo=0, hi=5, step=0.1, live=True,
                             help="What plankton is worth at its worst time of day: dawn for algae, dusk for "
                                  "animals. Only matters when daily rise and fall is above 0")
    food_radius: float = 0.6
    eat_reach: float = knob(2.0, "Mouth reach", lo=0.5, hi=6, step=0.1, live=True,
                            help="How close a plankton must be to the swimmer's centre to be eaten. "
                                 "Larger makes foraging easier")
    agent_radius: float = 0.9
    max_turn: float = knob(0.25, "Max turn rate (rad/tick)", lo=0.02, hi=1, step=0.01, live=True,
                           help="Fastest a swimmer can turn (yaw) or tilt (pitch) when the motor is at full output")
    turn_drag: float = knob(0.4, "Turning drag", lo=0.05, hi=1, step=0.05, live=True,
                            help="How quickly the water brings a turn to the rate the motors ask for, and stops it "
                                 "when they stop: the share of the difference made up each tick. 1: at once. For a "
                                 "sphere, water stops a spin about 3.3 times faster than a glide, hence 0.4")
    max_pitch: float = 1.3
    start_energy: float = knob(100.0, "Energy of random newcomers", lo=10, hi=500, step=5, live=True,
                               help="Starting energy for swimmers created from scratch (the initial population "
                                    "and top-ups below the minimum). Children get 'Energy given to child' instead")
    max_energy: float = knob(400.0, "Energy capacity of newcomers", lo=50, hi=1000, step=10, live=True,
                             help="Energy-capacity gene of swimmers created from scratch. Each swimmer can store "
                                  "at most its own capacity; eating beyond it is wasted. Children inherit their "
                                  "parent's capacity with a small mutation")
    base_cost: float = knob(0.08, "Metabolism per tick", lo=0, hi=1, step=0.005, live=True,
                            help="Energy a swimmer of standard mass burns each tick just by being alive")
    move_cost: float = knob(0.15, "Swim cost (x thrust²)", lo=0, hi=2, step=0.01, live=True,
                            help="Extra energy per tick for swimming, multiplied by thrust squared. "
                                 "Makes sprinting expensive")
    turn_cost: float = knob(0.04, "Turn cost (x turn effort²)", lo=0, hi=2, step=0.01, live=True,
                            help="Extra energy per tick for turning, multiplied by the turning motor's output "
                                 "squared, for yaw and pitch each. 0.04 is what water drag on a turning sphere of "
                                 "the swimmer's size comes to, next to a swim cost of 0.15")


@dataclass
class BodyConfig:
    """Body mass and size. Mass = lean body + fat storage (the energy-capacity gene) + brain
    (hidden neurons), measured relative to a standard newcomer (mass 1)."""
    lean_mass: float = knob(0.5, "Lean body mass", lo=0.05, hi=5, step=0.05, live=True,
                            help="Mass every swimmer has regardless of its genes")
    fat_mass: float = knob(0.001, "Mass per unit of energy capacity", lo=0, hi=0.01, step=0.0001, live=True,
                           help="How much a larger energy store weighs. With 0.001, a capacity of 400 adds 0.4")
    neuron_mass: float = knob(0.005, "Mass per hidden neuron", lo=0, hi=0.05, step=0.001, live=True,
                              help="How much each hidden neuron weighs. With 0.005, 20 neurons add 0.1")
    cap_min: float = knob(50.0, "Smallest energy capacity", lo=10, hi=1000, step=10, live=True,
                          help="Lower limit for the evolving energy-capacity gene")
    cap_max: float = knob(1500.0, "Largest energy capacity", lo=50, hi=5000, step=50, live=True,
                          help="Upper limit for the evolving energy-capacity gene")
    metabolic_exp: float = knob(1.0, "Metabolism scaling exponent", lo=0, hi=1.5, step=0.05, live=True,
                                help="Metabolism and swim cost scale with (relative mass) ^ this. 1: twice the "
                                     "mass burns twice the energy. 0.75 is the usual biological rule (Kleiber's "
                                     "law), which is kinder to large bodies; 0 makes size free")
    accel_exp: float = knob(0.33, "Acceleration penalty exponent", lo=0, hi=1, step=0.01, live=True,
                            help="Thrust acceleration (and so top speed) scales with (relative mass) ^ -this. "
                                 "Bigger bodies are slower")


@dataclass
class PredationConfig:
    """Swimmers eating swimmers. Nothing in the genome says 'predator': any swimmer much heavier
    than another can eat it when it gets close enough."""
    enabled: bool = knob(False, "Open feeding", live=True,
                         help="Off: plankton only. On: swimmers can also eat sufficiently smaller swimmers")
    size_ratio: float = knob(1.3, "Mass ratio needed to eat", lo=1.05, hi=10, step=0.05, live=True,
                             help="A swimmer can eat another whose mass is at most 1/this of its own")
    reach: float = knob(1.0, "Bite reach", lo=0, hi=6, step=0.1, live=True,
                        help="Extra distance beyond touching (predator radius + prey radius) at which a bite lands")
    efficiency: float = knob(0.5, "Energy kept from prey", lo=0, hi=1, step=0.05, live=True,
                             help="Fraction of the prey's energy (stored + body tissue) the predator gains. "
                                  "Real food chains keep well under 1")
    tissue_energy: float = knob(100.0, "Energy in body tissue", lo=0, hi=1000, step=10, live=True,
                                help="Energy in the flesh of a standard-mass swimmer (scales with mass), on top "
                                     "of whatever it has stored")
    grace: int = knob(300, "Newborn protection (ticks)", lo=0, hi=5000, step=50, live=True,
                      help="Swimmers younger than this cannot be eaten, so parents don't eat their own children "
                           "at birth")


@dataclass
class SensorConfig:
    """What each swimmer can perceive. Each sensor cone reports only how much darker it is than open
    water, because of things in view; distance and size are left for the brain to work out. Sight
    shortens in dim light. The field of view, cone width and sight range below are for an eye gene
    of 1 (every random newcomer); each swimmer's inherited eye gene scales them."""
    rays_h: int = knob(7, "Sensors across", lo=1, hi=25, step=1,
                       help="Columns in the vision grid. Each sensor adds 1 input")
    rays_v: int = knob(3, "Sensors up/down", lo=1, hi=11, step=1,
                       help="Rows in the vision grid. 1 gives a single horizontal band")
    fov_h_deg: float = knob(140.0, "Horizontal field of view", lo=10, hi=360, step=5,
                            help="Total left-to-right angle covered by the sensor grid, in degrees, for an eye "
                                 "gene of 1")
    fov_v_deg: float = knob(70.0, "Vertical field of view", lo=0, hi=180, step=5,
                            help="Total down-to-up angle covered by the sensor grid, in degrees, for an eye "
                                 "gene of 1")
    ray_range: float = knob(25.0, "Sight range", lo=5, hi=100, step=1,
                            help="Farthest distance a sensor can detect anything in full light, for an eye "
                                 "gene of 1. Shadows fade with distance, to 5% at this range")
    cone_deg: float = knob(22.0, "Sensor cone half-angle", lo=2, hi=60, step=1,
                           help="Each sensor sees objects within this angle of its axis, for an eye gene of 1. "
                                "Wide cones overlap and leave no blind spots; narrow cones are more precise")
    eye_min: float = knob(0.25, "Narrowest eye", lo=0.05, hi=1, step=0.05, live=True,
                          help="Lower limit of the eye gene: a telephoto eye with this fraction of the standard "
                               "field of view and cone width")
    eye_max: float = knob(2.5, "Widest eye", lo=1, hi=10, step=0.1, live=True,
                          help="Upper limit of the eye gene: a wide-angle eye. Also capped so the view stays "
                               "within 360° × 180°")
    zoom_range_exp: float = knob(0.5, "Sight range trade-off", lo=0, hi=1, step=0.05, live=True,
                                 help="Sight range scales with (eye gene) ^ -this, so narrow eyes see farther "
                                      "and wide eyes see nearer. 0: every eye sees equally far")


@dataclass
class BrainConfig:
    """Network structure of newly created (random) swimmers, and plasticity."""
    max_hidden: int = knob(32, "Max hidden neurons", lo=1, hi=128, step=1,
                           help="Upper bound on hidden neurons. Evolution can switch neurons on and off below it. "
                                "Memory and compute grow with the square of this")
    init_hidden: int = knob(20, "Initial hidden neurons (most)", lo=0, hi=128, step=1,
                            help="The most hidden neurons a random newcomer can have. Each gets a random number "
                                 "between the fewest and this. Capped at the maximum")
    init_hidden_min: int = knob(0, "Initial hidden neurons (fewest)", lo=0, hi=128, step=1,
                                help="The fewest hidden neurons a random newcomer can have. Set it equal to the most "
                                     "to give every newcomer the same number")
    init_density: float = knob(0.25, "Initial connection density", lo=0.01, hi=1, step=0.01,
                               help="Fraction of possible connections that exist in a random newcomer's brain")
    weight_scale: float = knob(1.0, "Initial weight scale", lo=0.1, hi=5, step=0.1,
                               help="Spread of random starting weights (scaled by each neuron's fan-in). "
                                    "Large values make newcomers twitchy and saturated")
    swim_urge: float = knob(1.0, "Newcomers' urge to swim", lo=0, hi=3, step=0.1, live=True,
                            help="Resting level of the thrust motor in random newcomers, which its inputs add to or "
                                 "subtract from. 1 alone gives 76% power. It is inherited and mutates, so evolution "
                                 "can turn it into drifting. 0: newcomers swim only when their senses drive them to")
    think_max: int = knob(16, "Slowest thinking (ticks per thought)", lo=1, hi=100, step=1,
                          help="Each swimmer inherits how many ticks pass between its thoughts, from 1 up to this. In "
                               "between, it senses nothing new and keeps swimming the way it last decided to. "
                               "1: everyone thinks every tick")
    direct_io: bool = knob(True, "Direct input→output connections",
                           help="Allow sensors to wire straight to motors, skipping the hidden layer. "
                                "Makes simple reflexes easy to evolve")
    plasticity: str = knob("oja", "Lifetime plasticity", choices=["none", "oja"],
                           help="Oja: unsupervised Hebbian learning that rewires input→hidden weights during "
                                "life, at a rate set by an evolved gene. Learned weights are not inherited")
    plastic_recurrent: bool = knob(True, "Recurrent weights also plastic",
                                   help="With plasticity on, also let hidden→hidden weights learn during life. "
                                        "Less stable")
    eta_max: float = knob(0.05, "Max learning rate", lo=0.001, hi=0.5, step=0.001,
                          help="Ceiling on the plasticity learning rate. Each swimmer's evolved gene picks a "
                               "rate between −max and +max (negative = anti-Hebbian)")


@dataclass
class MutationConfig:
    """How a child's genome differs from its parent's (all applied live)."""
    weight_rate: float = knob(0.1, "Weight mutation rate", lo=0, hi=1, step=0.01, live=True,
                              help="Chance each existing weight and bias is perturbed in a child")
    weight_sigma: float = knob(0.15, "Weight mutation size", lo=0, hi=2, step=0.01, live=True,
                               help="Standard deviation of the random nudge applied to a mutated weight")
    add_connection: float = knob(0.3, "Add connection", lo=0, hi=1, step=0.01, live=True,
                                 help="Chance per birth that one new connection is wired in with a random weight")
    remove_connection: float = knob(0.2, "Remove connection", lo=0, hi=1, step=0.01, live=True,
                                    help="Chance per birth that one existing connection is deleted")
    add_neuron: float = knob(0.05, "Add neuron", lo=0, hi=1, step=0.01, live=True,
                             help="Chance per birth that a new hidden neuron is switched on, with a few random "
                                  "inputs and at least one motor output. Needs room below the maximum")
    remove_neuron: float = knob(0.05, "Remove neuron", lo=0, hi=1, step=0.01, live=True,
                                help="Chance per birth that a hidden neuron is switched off along with all its "
                                     "connections")
    cap_sigma: float = knob(0.05, "Energy-capacity gene mutation", lo=0, hi=1, step=0.01, live=True,
                            help="Size of the random change to the energy-capacity gene each birth, as a "
                                 "fraction (0.05 = about ±5%)")
    eye_sigma: float = knob(0.05, "Eye gene mutation", lo=0, hi=1, step=0.01, live=True,
                            help="Size of the random change to the eye gene (field of view and cone width) "
                                 "each birth, as a fraction (0.05 = about ±5%)")
    think_sigma: float = knob(0.1, "Thinking-rate gene mutation", lo=0, hi=1, step=0.01, live=True,
                              help="Size of the random change to the ticks between thoughts each birth, as a "
                                   "fraction (0.1 = about ±10%). Only matters when slowest thinking is above 1")
    eta_sigma: float = knob(0.2, "Learning-rate gene mutation", lo=0, hi=2, step=0.01, live=True,
                            help="Size of the random nudge to the plasticity learning-rate gene each birth. "
                                 "Only matters when plasticity is on")


@dataclass
class EcologyConfig:
    """Births, deaths and the cost of having a brain."""
    capacity: int = knob(660, "Max population", lo=4, hi=2000, step=4,
                         help="Hard cap on living swimmers. When full, no one can reproduce until someone dies. "
                              "The main driver of speed and memory use")
    initial: int = knob(64, "Initial population", lo=1, hi=2000, step=1,
                        help="Random swimmers created at the start of a run. Capped at the maximum population")
    min_population: int = knob(15, "Min population (random newcomers below)", lo=0, hi=2000, step=1, live=True,
                               help="If the population drops below this, fresh random swimmers are added. "
                                    "0 lets the population go extinct")
    repro_energy: float = knob(130.0, "Energy needed to reproduce", lo=10, hi=1000, step=5, live=True,
                               help="A swimmer with at least this much energy (and old enough) has a child. "
                                    "Should be below the energy cap")
    child_energy: float = knob(50.0, "Energy given to child", lo=1, hi=500, step=5, live=True,
                               help="Energy the parent hands over to its child at birth")
    min_age: int = knob(100, "Min age to reproduce", lo=0, hi=10000, step=10, live=True,
                        help="Ticks a swimmer must live before it can reproduce")
    max_age: int = knob(6000, "Lifespan limit", lo=100, hi=100000, step=100, live=True,
                        help="Swimmers die of old age after this many ticks, keeping the population turning over")
    fire_cost: float = knob(0.001, "Energy per firing", lo=0, hi=0.05, step=0.0005, live=True,
                            help="Each time a swimmer thinks, every sensory, hidden and motor neuron that fires "
                                 "costs this much. Silent neurons are free, and so are sensory neurons with no "
                                 "connections")


@dataclass
class SimConfig:
    world: WorldConfig = field(default_factory=WorldConfig)
    body: BodyConfig = field(default_factory=BodyConfig)
    predation: PredationConfig = field(default_factory=PredationConfig)
    senses: SensorConfig = field(default_factory=SensorConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    mutation: MutationConfig = field(default_factory=MutationConfig)
    ecology: EcologyConfig = field(default_factory=EcologyConfig)
    seed: int = 0


GROUPS = [("brain", "Brain"), ("mutation", "Mutation"), ("ecology", "Ecology"),
          ("body", "Body size"), ("predation", "Feeding"), ("senses", "Senses"), ("world", "World")]


def schema(cfg: SimConfig):
    """Describe every knob (with its current value) for the settings UI."""
    out = []
    for key, title in GROUPS:
        group = getattr(cfg, key)
        items = []
        for f in fields(group):
            if "label" not in f.metadata:
                continue
            m = f.metadata
            items.append({"key": f"{key}.{f.name}", "label": m["label"], "value": getattr(group, f.name),
                          "type": type(f.default).__name__, "lo": m["lo"], "hi": m["hi"], "step": m["step"],
                          "choices": m["choices"], "live": m["live"], "help": m["help"],
                          "default": f.default})
        out.append({"key": key, "title": title, "doc": (type(group).__doc__ or "").strip(), "items": items})
    return out


def apply(cfg: SimConfig, values: dict, live_only=False):
    """Set `group.field` values with type coercion and clamping.
    Returns the keys that changed. With live_only, non-live keys are ignored."""
    changed = []
    for key, raw in values.items():
        gname, _, fname = key.partition(".")
        group = getattr(cfg, gname, None) if gname in dict(GROUPS) else None
        f = next((f for f in fields(group) if f.name == fname), None) if group is not None else None
        if f is None or "label" not in f.metadata or (live_only and not f.metadata["live"]):
            continue
        m, kind = f.metadata, type(f.default)
        if kind is bool:
            v = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "on", "yes")
        elif kind is str:
            v = str(raw)
            if m["choices"] and v not in m["choices"]:
                continue
        else:
            v = kind(float(raw))
            if m["lo"] is not None:
                v = max(v, kind(m["lo"]))
            if m["hi"] is not None:
                v = min(v, kind(m["hi"]))
        if getattr(group, fname) != v:
            setattr(group, fname, v)
            changed.append(key)
    return changed


def to_dict(cfg: SimConfig):
    return asdict(cfg)


def from_dict(d: dict) -> SimConfig:
    cfg = SimConfig(seed=d.get("seed", 0))
    for key, _ in GROUPS:
        group = getattr(cfg, key)
        for name, v in d.get(key, {}).items():
            if hasattr(group, name):
                setattr(group, name, v)
    return cfg
