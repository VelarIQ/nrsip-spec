"""NRS Reasoning — Common-Sense Bootstrapper.

Generate obvious relations from templates, property inheritance,
transitivity closure, default reasoning, and spatial/physical
common sense.

Gives the system background knowledge humans take for granted.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType


# ── Taxonomic Knowledge Templates ────────────────────────────────────────────

_TAXONOMY: Dict[str, List[str]] = {
    # Biology
    "animal": ["mammal", "bird", "fish", "reptile", "insect", "amphibian", "arachnid", "crustacean"],
    "mammal": ["dog", "cat", "human", "whale", "elephant", "horse", "mouse", "bat", "dolphin", "bear", "lion", "tiger", "rabbit", "deer", "monkey", "gorilla"],
    "bird": ["eagle", "sparrow", "penguin", "parrot", "owl", "hawk", "crow", "flamingo", "hummingbird"],
    "fish": ["salmon", "shark", "trout", "tuna", "cod", "swordfish", "catfish", "goldfish"],
    "reptile": ["snake", "lizard", "turtle", "crocodile", "alligator", "gecko", "iguana"],
    "insect": ["ant", "bee", "butterfly", "mosquito", "beetle", "dragonfly", "grasshopper", "cockroach"],
    "amphibian": ["frog", "toad", "salamander", "newt"],
    "microorganism": ["bacteria", "virus", "fungus", "protozoa", "archaea"],
    "plant": ["tree", "flower", "grass", "fern", "moss", "shrub", "vine", "algae", "cactus"],
    "tree": ["oak", "pine", "maple", "birch", "willow", "cedar", "redwood", "eucalyptus", "palm"],
    "flower": ["rose", "tulip", "sunflower", "lily", "orchid", "daisy", "lavender"],
    "fruit": ["apple", "banana", "orange", "grape", "strawberry", "mango", "peach", "watermelon", "lemon", "cherry", "pineapple", "blueberry"],
    "vegetable": ["carrot", "potato", "tomato", "broccoli", "spinach", "onion", "pepper", "lettuce", "garlic"],
    "organ": ["heart", "brain", "liver", "kidney", "stomach", "lung", "pancreas", "spleen", "intestine", "bladder"],
    "body system": ["circulatory system", "nervous system", "digestive system", "respiratory system", "immune system", "endocrine system", "skeletal system", "muscular system"],

    # Physical sciences
    "element": ["hydrogen", "helium", "carbon", "nitrogen", "oxygen", "iron", "gold", "silver", "copper", "uranium", "sodium", "calcium", "potassium"],
    "subatomic particle": ["proton", "neutron", "electron", "photon", "neutrino", "quark", "boson"],
    "force": ["gravity", "electromagnetic force", "strong nuclear force", "weak nuclear force", "friction", "tension", "drag"],
    "state of matter": ["solid", "liquid", "gas", "plasma"],
    "celestial body": ["star", "planet", "moon", "asteroid", "comet", "galaxy", "nebula", "black hole", "neutron star", "pulsar"],
    "planet": ["mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"],

    # Materials & substances
    "metal": ["iron", "copper", "gold", "silver", "aluminum", "steel", "titanium", "platinum", "zinc", "lead", "tin"],
    "liquid": ["water", "oil", "blood", "milk", "gasoline", "ethanol", "mercury", "acid"],
    "gas": ["oxygen", "nitrogen", "carbon dioxide", "hydrogen", "methane", "helium", "ozone", "ammonia"],
    "material": ["wood", "stone", "plastic", "glass", "metal", "fabric", "concrete", "rubber", "ceramic", "carbon fiber"],

    # Energy & physics concepts
    "energy": ["heat", "light", "electricity", "sound", "kinetic energy", "potential energy", "nuclear energy", "chemical energy", "solar energy", "thermal energy"],
    "wave": ["light wave", "sound wave", "radio wave", "microwave", "x-ray", "gamma ray", "ultraviolet", "infrared"],

    # Weather & geology
    "weather": ["rain", "snow", "wind", "thunder", "fog", "hail", "tornado", "hurricane", "drought", "blizzard"],
    "natural disaster": ["earthquake", "tsunami", "volcanic eruption", "hurricane", "tornado", "flood", "wildfire", "landslide", "avalanche"],
    "geological feature": ["mountain", "valley", "canyon", "cave", "volcano", "plateau", "delta", "island"],
    "biome": ["forest", "desert", "tundra", "grassland", "ocean", "wetland", "rainforest", "savanna", "coral reef"],

    # Technology
    "vehicle": ["car", "truck", "bicycle", "airplane", "boat", "train", "helicopter", "submarine", "motorcycle", "spacecraft"],
    "computer component": ["cpu", "gpu", "ram", "hard drive", "motherboard", "power supply", "network card"],
    "programming language": ["python", "javascript", "java", "c", "rust", "go", "swift", "kotlin", "typescript"],
    "network protocol": ["tcp", "udp", "http", "https", "dns", "ssh", "ftp", "websocket"],
    "data structure": ["array", "linked list", "hash table", "binary tree", "graph", "stack", "queue", "heap"],

    # Health & medicine
    "disease": ["cancer", "diabetes", "influenza", "malaria", "alzheimer", "parkinsons", "tuberculosis", "hiv",
                 "heart disease", "stroke", "asthma", "arthritis", "hepatitis", "pneumonia"],
    "vitamin": ["vitamin a", "vitamin b", "vitamin c", "vitamin d", "vitamin e", "vitamin k"],
    "nutrient": ["protein", "carbohydrate", "fat", "fiber", "mineral", "vitamin", "water"],
    "medical specialty": ["cardiology", "neurology", "oncology", "pediatrics", "surgery", "radiology", "psychiatry"],

    # Social sciences
    "emotion": ["happiness", "sadness", "anger", "fear", "surprise", "disgust", "contempt", "trust", "anticipation", "love", "anxiety", "grief", "jealousy"],
    "government type": ["democracy", "monarchy", "republic", "dictatorship", "theocracy", "oligarchy"],
    "economic system": ["capitalism", "socialism", "communism", "mixed economy", "feudalism"],
    "social institution": ["family", "education", "government", "religion", "economy", "healthcare", "legal system", "media"],

    # Arts & culture
    "art form": ["painting", "sculpture", "music", "literature", "film", "theater", "dance", "photography", "architecture"],
    "musical instrument": ["piano", "guitar", "violin", "drums", "flute", "trumpet", "cello", "saxophone"],
    "literary genre": ["fiction", "nonfiction", "poetry", "drama", "fantasy", "science fiction", "mystery", "biography"],
}

_PROPERTY_INHERITANCE: Dict[str, Dict[str, Any]] = {
    "animal": {"alive": True, "needs_food": True, "needs_water": True, "can_move": True, "mortal": True, "has_cells": True},
    "mammal": {"warm_blooded": True, "has_hair": True, "breathes_air": True, "gives_birth": True, "produces_milk": True},
    "bird": {"has_feathers": True, "lays_eggs": True, "has_wings": True, "warm_blooded": True, "has_beak": True},
    "fish": {"lives_in_water": True, "has_gills": True, "cold_blooded": True, "has_fins": True, "lays_eggs": True},
    "reptile": {"cold_blooded": True, "has_scales": True, "breathes_air": True, "lays_eggs": True},
    "insect": {"has_exoskeleton": True, "has_six_legs": True, "cold_blooded": True, "small": True},
    "amphibian": {"cold_blooded": True, "lives_in_water_and_land": True, "has_moist_skin": True},
    "plant": {"alive": True, "needs_sunlight": True, "produces_oxygen": True, "stationary": True, "has_cells": True, "performs_photosynthesis": True},
    "tree": {"has_roots": True, "has_trunk": True, "has_leaves": True, "tall": True, "perennial": True},
    "fruit": {"edible": True, "contains_seeds": True, "grows_on_plant": True, "has_nutrients": True},
    "vegetable": {"edible": True, "has_nutrients": True, "grows_in_soil": True},
    "liquid": {"has_volume": True, "flows": True, "takes_container_shape": True, "has_surface_tension": True},
    "metal": {"conducts_electricity": True, "conducts_heat": True, "solid_at_room_temp": True, "malleable": True, "lustrous": True},
    "gas": {"fills_container": True, "compressible": True, "has_no_fixed_shape": True, "has_no_fixed_volume": True},
    "vehicle": {"needs_energy": True, "transports": True, "human_made": True, "has_controls": True},
    "organ": {"part_of_body": True, "has_specific_function": True, "made_of_tissue": True},
    "disease": {"affects_health": True, "has_symptoms": True, "may_be_treatable": True},
    "element": {"has_atomic_number": True, "has_atomic_mass": True, "made_of_atoms": True},
    "planet": {"orbits_star": True, "has_gravity": True, "spherical": True},
    "star": {"produces_light": True, "produces_heat": True, "made_of_plasma": True, "has_gravity": True},
    "microorganism": {"microscopic": True, "alive": True, "reproduces": True},
    "emotion": {"psychological": True, "affects_behavior": True, "subjective": True},
}

# ── Causal Common-Sense Templates ────────────────────────────────────────────

_CAUSAL_TEMPLATES: List[Tuple[str, str, RelationType, float]] = [
    # Physics & chemistry fundamentals
    ("fire", "heat", RelationType.CAUSES, 0.95),
    ("fire", "light", RelationType.CAUSES, 0.9),
    ("fire", "smoke", RelationType.PRODUCES, 0.85),
    ("gravity", "falling", RelationType.CAUSES, 0.95),
    ("gravity", "weight", RelationType.CAUSES, 0.95),
    ("gravity", "orbital motion", RelationType.CAUSES, 0.9),
    ("friction", "heat", RelationType.PRODUCES, 0.85),
    ("friction", "wear", RelationType.CAUSES, 0.8),
    ("pressure", "compression", RelationType.CAUSES, 0.8),
    ("pressure", "boiling point change", RelationType.CAUSES, 0.75),
    ("nuclear fission", "energy", RelationType.PRODUCES, 0.95),
    ("nuclear fission", "radiation", RelationType.PRODUCES, 0.9),
    ("nuclear fusion", "energy", RelationType.PRODUCES, 0.95),
    ("combustion", "carbon dioxide", RelationType.PRODUCES, 0.9),
    ("combustion", "water vapor", RelationType.PRODUCES, 0.85),
    ("oxidation", "rust", RelationType.PRODUCES, 0.85),
    ("acceleration", "force", RelationType.CORRELATES, 0.95),
    ("voltage", "current", RelationType.CAUSES, 0.9),
    ("current", "magnetic field", RelationType.PRODUCES, 0.9),
    ("magnetic field", "induction", RelationType.CAUSES, 0.85),

    # Phase transitions
    ("freezing", "ice", RelationType.PRODUCES, 0.95),
    ("melting", "liquid", RelationType.PRODUCES, 0.95),
    ("evaporation", "vapor", RelationType.PRODUCES, 0.9),
    ("evaporation", "cloud formation", RelationType.CAUSES, 0.8),
    ("condensation", "rain", RelationType.CAUSES, 0.85),
    ("condensation", "dew", RelationType.PRODUCES, 0.8),
    ("sublimation", "gas", RelationType.PRODUCES, 0.85),
    ("heating", "expansion", RelationType.CAUSES, 0.85),
    ("cooling", "contraction", RelationType.CAUSES, 0.85),

    # Biology & life sciences
    ("photosynthesis", "glucose", RelationType.PRODUCES, 0.9),
    ("photosynthesis", "oxygen", RelationType.PRODUCES, 0.9),
    ("respiration", "energy", RelationType.PRODUCES, 0.9),
    ("respiration", "carbon dioxide", RelationType.PRODUCES, 0.85),
    ("dna replication", "cell division", RelationType.ENABLES, 0.9),
    ("mutation", "genetic variation", RelationType.CAUSES, 0.85),
    ("natural selection", "evolution", RelationType.CAUSES, 0.9),
    ("evolution", "adaptation", RelationType.CAUSES, 0.85),
    ("pollination", "fruit production", RelationType.ENABLES, 0.9),
    ("decomposition", "nutrient recycling", RelationType.CAUSES, 0.85),
    ("predation", "population control", RelationType.CAUSES, 0.8),
    ("symbiosis", "mutual benefit", RelationType.CAUSES, 0.75),
    ("mitosis", "growth", RelationType.ENABLES, 0.9),
    ("meiosis", "genetic diversity", RelationType.ENABLES, 0.9),
    ("protein synthesis", "cell function", RelationType.ENABLES, 0.9),
    ("enzyme", "chemical reaction speed", RelationType.CAUSES, 0.85),
    ("antibody", "immune defense", RelationType.ENABLES, 0.9),
    ("neurotransmitter", "nerve signal", RelationType.ENABLES, 0.9),
    ("hormone", "body regulation", RelationType.CAUSES, 0.85),
    ("insulin", "blood sugar reduction", RelationType.CAUSES, 0.9),
    ("adrenaline", "fight or flight response", RelationType.CAUSES, 0.9),

    # Health & medicine
    ("smoking", "lung cancer", RelationType.CAUSES, 0.85),
    ("smoking", "heart disease", RelationType.CAUSES, 0.8),
    ("smoking", "emphysema", RelationType.CAUSES, 0.8),
    ("obesity", "diabetes", RelationType.CAUSES, 0.75),
    ("obesity", "heart disease", RelationType.CAUSES, 0.75),
    ("high blood pressure", "stroke", RelationType.CAUSES, 0.8),
    ("high blood pressure", "heart attack", RelationType.CAUSES, 0.75),
    ("high cholesterol", "atherosclerosis", RelationType.CAUSES, 0.8),
    ("atherosclerosis", "heart attack", RelationType.CAUSES, 0.85),
    ("atherosclerosis", "stroke", RelationType.CAUSES, 0.8),
    ("bacteria", "infection", RelationType.CAUSES, 0.85),
    ("virus", "infection", RelationType.CAUSES, 0.85),
    ("infection", "inflammation", RelationType.CAUSES, 0.85),
    ("inflammation", "pain", RelationType.CAUSES, 0.8),
    ("inflammation", "tissue damage", RelationType.CAUSES, 0.75),
    ("vaccination", "immunity", RelationType.CAUSES, 0.85),
    ("antibiotic", "bacteria death", RelationType.CAUSES, 0.85),
    ("exercise", "fitness", RelationType.CAUSES, 0.8),
    ("exercise", "weight loss", RelationType.CAUSES, 0.7),
    ("exercise", "muscle growth", RelationType.CAUSES, 0.75),
    ("exercise", "endorphin release", RelationType.CAUSES, 0.8),
    ("sleep deprivation", "cognitive impairment", RelationType.CAUSES, 0.85),
    ("sleep deprivation", "immune weakness", RelationType.CAUSES, 0.75),
    ("dehydration", "organ failure", RelationType.CAUSES, 0.7),
    ("malnutrition", "immune weakness", RelationType.CAUSES, 0.8),
    ("radiation exposure", "dna damage", RelationType.CAUSES, 0.85),
    ("dna damage", "cancer", RelationType.CAUSES, 0.7),
    ("stress", "cortisol release", RelationType.CAUSES, 0.85),
    ("chronic stress", "immune suppression", RelationType.CAUSES, 0.75),
    ("alcohol", "liver damage", RelationType.CAUSES, 0.75),
    ("sugar", "tooth decay", RelationType.CAUSES, 0.8),
    ("sunlight", "vitamin d production", RelationType.CAUSES, 0.85),
    ("uv radiation", "skin damage", RelationType.CAUSES, 0.8),
    ("aging", "cell deterioration", RelationType.CAUSES, 0.8),
    ("aging", "cognitive decline", RelationType.CAUSES, 0.6),
    ("concussion", "brain damage", RelationType.CAUSES, 0.7),

    # Nutrition
    ("protein", "muscle repair", RelationType.ENABLES, 0.85),
    ("calcium", "bone strength", RelationType.ENABLES, 0.85),
    ("iron", "oxygen transport", RelationType.ENABLES, 0.85),
    ("vitamin c", "immune function", RelationType.ENABLES, 0.8),
    ("fiber", "digestive health", RelationType.ENABLES, 0.8),
    ("antioxidant", "cell protection", RelationType.ENABLES, 0.8),
    ("omega 3", "brain health", RelationType.ENABLES, 0.75),

    # Weather & earth science
    ("rain", "wetness", RelationType.CAUSES, 0.95),
    ("rain", "flood", RelationType.CAUSES, 0.6),
    ("sun", "light", RelationType.PRODUCES, 0.95),
    ("sun", "heat", RelationType.PRODUCES, 0.9),
    ("wind", "erosion", RelationType.CAUSES, 0.7),
    ("wind", "wave formation", RelationType.CAUSES, 0.75),
    ("ice", "cold", RelationType.CORRELATES, 0.9),
    ("earthquake", "destruction", RelationType.CAUSES, 0.85),
    ("earthquake", "tsunami", RelationType.CAUSES, 0.6),
    ("volcanic eruption", "ash cloud", RelationType.PRODUCES, 0.9),
    ("volcanic eruption", "lava flow", RelationType.PRODUCES, 0.9),
    ("tectonic plate movement", "earthquake", RelationType.CAUSES, 0.85),
    ("tectonic plate movement", "mountain formation", RelationType.CAUSES, 0.8),
    ("ocean current", "climate", RelationType.CAUSES, 0.75),
    ("deforestation", "habitat loss", RelationType.CAUSES, 0.85),
    ("deforestation", "soil erosion", RelationType.CAUSES, 0.8),
    ("deforestation", "carbon dioxide increase", RelationType.CAUSES, 0.8),
    ("carbon dioxide increase", "greenhouse effect", RelationType.CAUSES, 0.85),
    ("greenhouse effect", "global warming", RelationType.CAUSES, 0.85),
    ("global warming", "ice cap melting", RelationType.CAUSES, 0.8),
    ("global warming", "sea level rise", RelationType.CAUSES, 0.8),
    ("global warming", "extreme weather", RelationType.CAUSES, 0.75),
    ("sea level rise", "coastal flooding", RelationType.CAUSES, 0.85),
    ("drought", "crop failure", RelationType.CAUSES, 0.8),
    ("drought", "water shortage", RelationType.CAUSES, 0.9),
    ("overfishing", "species decline", RelationType.CAUSES, 0.8),
    ("pollution", "disease", RelationType.CAUSES, 0.7),
    ("pollution", "ecosystem damage", RelationType.CAUSES, 0.8),
    ("ocean acidification", "coral death", RelationType.CAUSES, 0.8),
    ("urbanization", "habitat loss", RelationType.CAUSES, 0.75),
    ("soil erosion", "desertification", RelationType.CAUSES, 0.7),

    # Psychology & cognition
    ("stress", "anxiety", RelationType.CAUSES, 0.7),
    ("anxiety", "insomnia", RelationType.CAUSES, 0.65),
    ("fear", "adrenaline release", RelationType.CAUSES, 0.85),
    ("reward", "dopamine release", RelationType.CAUSES, 0.85),
    ("dopamine", "motivation", RelationType.CAUSES, 0.8),
    ("serotonin", "mood regulation", RelationType.CAUSES, 0.8),
    ("isolation", "depression", RelationType.CAUSES, 0.65),
    ("trauma", "ptsd", RelationType.CAUSES, 0.6),
    ("meditation", "stress reduction", RelationType.CAUSES, 0.75),
    ("learning", "neural pathway formation", RelationType.CAUSES, 0.85),
    ("repetition", "memory consolidation", RelationType.CAUSES, 0.8),
    ("sleep", "memory consolidation", RelationType.CAUSES, 0.8),
    ("sleep", "rest", RelationType.CAUSES, 0.9),
    ("cognitive load", "decision fatigue", RelationType.CAUSES, 0.75),

    # Economics & society
    ("inflation", "purchasing power decrease", RelationType.CAUSES, 0.9),
    ("unemployment", "poverty", RelationType.CAUSES, 0.7),
    ("education", "knowledge", RelationType.CAUSES, 0.8),
    ("education", "higher income", RelationType.CAUSES, 0.65),
    ("investment", "economic growth", RelationType.CAUSES, 0.7),
    ("supply increase", "price decrease", RelationType.CAUSES, 0.8),
    ("demand increase", "price increase", RelationType.CAUSES, 0.8),
    ("interest rate increase", "borrowing decrease", RelationType.CAUSES, 0.8),
    ("money printing", "inflation", RelationType.CAUSES, 0.75),
    ("trade", "economic growth", RelationType.CAUSES, 0.7),
    ("corruption", "economic inequality", RelationType.CAUSES, 0.7),
    ("war", "destruction", RelationType.CAUSES, 0.9),
    ("war", "displacement", RelationType.CAUSES, 0.85),
    ("poverty", "crime", RelationType.CAUSES, 0.55),
    ("inequality", "social unrest", RelationType.CAUSES, 0.6),
    ("cooperation", "success", RelationType.ENABLES, 0.7),
    ("practice", "skill", RelationType.CAUSES, 0.8),
    ("innovation", "economic growth", RelationType.CAUSES, 0.75),
    ("automation", "job displacement", RelationType.CAUSES, 0.7),
    ("automation", "productivity increase", RelationType.CAUSES, 0.8),
    ("population growth", "resource scarcity", RelationType.CAUSES, 0.65),

    # Technology & computing
    ("algorithm", "computation", RelationType.ENABLES, 0.9),
    ("encryption", "data security", RelationType.ENABLES, 0.9),
    ("bandwidth", "data transfer speed", RelationType.ENABLES, 0.85),
    ("electricity", "light", RelationType.ENABLES, 0.85),
    ("electricity", "computation", RelationType.ENABLES, 0.9),
    ("internet", "communication", RelationType.ENABLES, 0.9),
    ("transistor", "computation", RelationType.ENABLES, 0.9),
    ("semiconductor", "electronics", RelationType.ENABLES, 0.9),
    ("compiler", "machine code", RelationType.PRODUCES, 0.9),
    ("database", "data storage", RelationType.ENABLES, 0.9),
    ("cache", "access speed improvement", RelationType.CAUSES, 0.85),
    ("parallel processing", "speed improvement", RelationType.CAUSES, 0.8),

    # Human basics
    ("food", "energy", RelationType.PRODUCES, 0.85),
    ("water", "life", RelationType.ENABLES, 0.95),
    ("oxygen", "breathing", RelationType.ENABLES, 0.95),
    ("hunger", "eating", RelationType.CAUSES, 0.85),
    ("thirst", "drinking", RelationType.CAUSES, 0.85),
    ("cold", "hypothermia", RelationType.CAUSES, 0.6),
    ("heat", "dehydration", RelationType.CAUSES, 0.6),
    ("blood loss", "death", RelationType.CAUSES, 0.7),
    ("organ failure", "death", RelationType.CAUSES, 0.85),
    ("brain death", "death", RelationType.CAUSES, 0.95),

    # Space & astronomy
    ("star", "light", RelationType.PRODUCES, 0.95),
    ("star", "heat", RelationType.PRODUCES, 0.95),
    ("supernova", "heavy elements", RelationType.PRODUCES, 0.9),
    ("supernova", "neutron star", RelationType.PRODUCES, 0.7),
    ("gravitational collapse", "black hole", RelationType.CAUSES, 0.8),
    ("solar wind", "aurora", RelationType.CAUSES, 0.85),
    ("moon gravity", "tides", RelationType.CAUSES, 0.9),
]

# ── Spatial / Physical Defaults ──────────────────────────────────────────────

_SPATIAL_DEFAULTS: List[Tuple[str, str, RelationType, float]] = [
    ("container", "contents", RelationType.PART_OF, 0.7),
    ("surface", "object", RelationType.CORRELATES, 0.5),
    ("up", "down", RelationType.CONTRADICTS, 0.9),
    ("left", "right", RelationType.CONTRADICTS, 0.9),
    ("inside", "outside", RelationType.CONTRADICTS, 0.9),
    ("hot", "cold", RelationType.CONTRADICTS, 0.85),
    ("light", "dark", RelationType.CONTRADICTS, 0.85),
    ("alive", "dead", RelationType.CONTRADICTS, 0.95),
    ("wet", "dry", RelationType.CONTRADICTS, 0.85),
    ("solid", "liquid", RelationType.CONTRADICTS, 0.7),
    ("liquid", "gas", RelationType.CONTRADICTS, 0.7),
    ("large", "small", RelationType.CONTRADICTS, 0.85),
    ("fast", "slow", RelationType.CONTRADICTS, 0.85),
    ("heavy", "light", RelationType.CONTRADICTS, 0.85),
    ("strong", "weak", RelationType.CONTRADICTS, 0.85),
    ("full", "empty", RelationType.CONTRADICTS, 0.9),
    ("open", "closed", RelationType.CONTRADICTS, 0.9),
    ("healthy", "sick", RelationType.CONTRADICTS, 0.85),
    ("young", "old", RelationType.CONTRADICTS, 0.8),
    ("rich", "poor", RelationType.CONTRADICTS, 0.8),
    ("cause", "effect", RelationType.CORRELATES, 0.9),
    ("question", "answer", RelationType.CORRELATES, 0.9),
    ("problem", "solution", RelationType.CORRELATES, 0.9),
    ("supply", "demand", RelationType.CORRELATES, 0.85),
    ("risk", "reward", RelationType.CORRELATES, 0.75),
    ("input", "output", RelationType.CORRELATES, 0.85),
    ("stimulus", "response", RelationType.CORRELATES, 0.85),
    ("hypothesis", "experiment", RelationType.CORRELATES, 0.8),
]

_PROCESS_CHAINS: List[List[Tuple[str, str, float]]] = [
    [("eating", "digestion", 0.9), ("digestion", "nutrient absorption", 0.9),
     ("nutrient absorption", "energy production", 0.85), ("energy production", "cell function", 0.85)],
    [("sunlight", "photosynthesis", 0.9), ("photosynthesis", "glucose production", 0.9),
     ("glucose production", "plant growth", 0.85), ("plant growth", "oxygen release", 0.85)],
    [("injury", "bleeding", 0.8), ("bleeding", "clotting", 0.85),
     ("clotting", "scab formation", 0.85), ("scab formation", "healing", 0.85)],
    [("water evaporation", "cloud formation", 0.85), ("cloud formation", "precipitation", 0.8),
     ("precipitation", "water runoff", 0.85), ("water runoff", "river flow", 0.8),
     ("river flow", "ocean", 0.8)],
    [("stimulus detection", "nerve impulse", 0.9), ("nerve impulse", "brain processing", 0.9),
     ("brain processing", "motor response", 0.85), ("motor response", "muscle contraction", 0.85)],
    [("observation", "hypothesis", 0.8), ("hypothesis", "experiment", 0.85),
     ("experiment", "data collection", 0.9), ("data collection", "analysis", 0.9),
     ("analysis", "conclusion", 0.85)],
    [("saving money", "investment", 0.75), ("investment", "compound interest", 0.8),
     ("compound interest", "wealth growth", 0.8)],
    [("cell damage", "immune response", 0.85), ("immune response", "white blood cell activation", 0.9),
     ("white blood cell activation", "pathogen destruction", 0.85), ("pathogen destruction", "recovery", 0.8)],
    [("tectonic stress", "fault rupture", 0.8), ("fault rupture", "seismic waves", 0.9),
     ("seismic waves", "ground shaking", 0.9), ("ground shaking", "structural damage", 0.8)],
    [("fuel combustion", "piston movement", 0.9), ("piston movement", "crankshaft rotation", 0.9),
     ("crankshaft rotation", "wheel rotation", 0.85), ("wheel rotation", "vehicle motion", 0.9)],
]


# ── Bootstrapper ─────────────────────────────────────────────────────────────

@dataclass
class BootstrapReport:
    taxonomy_edges: int = 0
    causal_edges: int = 0
    property_edges: int = 0
    spatial_edges: int = 0
    process_edges: int = 0
    transitive_edges: int = 0
    total_edges: int = 0
    time_ms: float = 0.0


class CommonSenseBootstrapper:
    """Generate common-sense knowledge and inject it into the graph."""

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def bootstrap_all(self) -> BootstrapReport:
        t0 = time.time()
        report = BootstrapReport()
        report.taxonomy_edges = self._inject_taxonomy()
        report.causal_edges = self._inject_causal()
        report.property_edges = self._inject_properties()
        report.spatial_edges = self._inject_spatial()
        report.process_edges = self._inject_processes()
        report.transitive_edges = self._run_transitivity()
        report.total_edges = (
            report.taxonomy_edges + report.causal_edges +
            report.property_edges + report.spatial_edges +
            report.process_edges + report.transitive_edges
        )
        report.time_ms = (time.time() - t0) * 1000
        return report

    def bootstrap_taxonomy(self) -> int:
        return self._inject_taxonomy()

    def bootstrap_causal(self) -> int:
        return self._inject_causal()

    def run_transitivity(self, max_rounds: int = 3) -> int:
        return self._run_transitivity(max_rounds)

    def _inject_taxonomy(self) -> int:
        count = 0
        for parent, children in _TAXONOMY.items():
            for child in children:
                if not self._graph.has_edge(child, parent, RelationType.IS_A):
                    self._graph.add_edge(
                        child, parent, RelationType.IS_A, 0.95,
                        domain="common_sense", evidence="taxonomy template",
                    )
                    count += 1
        return count

    def _inject_causal(self) -> int:
        count = 0
        for src, tgt, rel, conf in _CAUSAL_TEMPLATES:
            if not self._graph.has_edge(src, tgt, rel):
                self._graph.add_edge(
                    src, tgt, rel, conf,
                    domain="common_sense", evidence="causal template",
                )
                count += 1
        return count

    def _inject_properties(self) -> int:
        count = 0
        for category, props in _PROPERTY_INHERITANCE.items():
            children = _TAXONOMY.get(category, [])
            for prop_name, prop_val in props.items():
                prop_concept = prop_name.replace("_", " ")
                if not self._graph.has_edge(category, prop_concept, RelationType.CORRELATES):
                    self._graph.add_edge(
                        category, prop_concept, RelationType.CORRELATES, 0.9,
                        domain="common_sense", evidence="property template",
                    )
                    count += 1

                for child in children:
                    if not self._graph.has_edge(child, prop_concept, RelationType.CORRELATES):
                        self._graph.add_edge(
                            child, prop_concept, RelationType.CORRELATES, 0.8,
                            domain="common_sense", evidence=f"inherited from {category}",
                        )
                        count += 1
        return count

    def _inject_spatial(self) -> int:
        count = 0
        for src, tgt, rel, conf in _SPATIAL_DEFAULTS:
            if not self._graph.has_edge(src, tgt, rel):
                self._graph.add_edge(
                    src, tgt, rel, conf,
                    domain="common_sense", evidence="spatial/physical default",
                )
                count += 1
        return count

    def _inject_processes(self) -> int:
        count = 0
        for chain in _PROCESS_CHAINS:
            for src, tgt, conf in chain:
                if not self._graph.has_edge(src, tgt, RelationType.CAUSES):
                    self._graph.add_edge(
                        src, tgt, RelationType.CAUSES, conf,
                        domain="common_sense", evidence="process chain template",
                    )
                    count += 1
        return count

    def _run_transitivity(self, max_rounds: int = 3) -> int:
        total_new = 0
        for _ in range(max_rounds):
            new_this_round = self._one_transitivity_pass()
            total_new += new_this_round
            if new_this_round == 0:
                break
        return total_new

    def _one_transitivity_pass(self) -> int:
        new_edges = 0
        is_a_edges = [
            e for e in self._graph.all_edges()
            if e.relation == RelationType.IS_A
        ]

        for edge in is_a_edges:
            child = edge.source
            parent = edge.target

            for parent_edge in self._graph.outgoing(parent):
                if parent_edge.relation == RelationType.IS_A:
                    grandparent = parent_edge.target
                    if not self._graph.has_edge(child, grandparent, RelationType.IS_A):
                        self._graph.add_edge(
                            child, grandparent, RelationType.IS_A,
                            edge.confidence * parent_edge.confidence * 0.9,
                            domain="common_sense",
                            evidence=f"transitive: {child} IS_A {parent} IS_A {grandparent}",
                        )
                        new_edges += 1

        return new_edges


# ── Default Reasoner ─────────────────────────────────────────────────────────

class DefaultReasoner:
    """Answer questions using common-sense defaults.

    "Can dogs move?" → Yes, because dogs IS_A mammal IS_A animal,
    and animals have property can_move.
    """

    def __init__(self, graph: CausalGraph) -> None:
        self._graph = graph

    def has_property(self, concept: str, prop: str) -> Tuple[bool, float, str]:
        concept = concept.lower().strip()
        prop = prop.lower().strip().replace("_", " ")

        for edge in self._graph.outgoing(concept):
            if edge.target == prop:
                return True, edge.confidence, f"direct: {concept} → {prop}"

        for edge in self._graph.outgoing(concept, RelationType.IS_A):
            parent = edge.target
            for pe in self._graph.outgoing(parent):
                if pe.target == prop:
                    conf = edge.confidence * pe.confidence
                    return True, conf, f"inherited: {concept} IS_A {parent} → {prop}"

            for pe2 in self._graph.outgoing(parent, RelationType.IS_A):
                grandparent = pe2.target
                for gpe in self._graph.outgoing(grandparent):
                    if gpe.target == prop:
                        conf = edge.confidence * pe2.confidence * gpe.confidence
                        return True, conf, f"inherited: {concept} IS_A {parent} IS_A {grandparent} → {prop}"

        return False, 0.0, "not found"

    def what_properties(self, concept: str) -> List[Tuple[str, float, str]]:
        concept = concept.lower().strip()
        props: List[Tuple[str, float, str]] = []
        seen: Set[str] = set()

        for edge in self._graph.outgoing(concept, RelationType.CORRELATES):
            if edge.target not in seen:
                seen.add(edge.target)
                props.append((edge.target, edge.confidence, "direct"))

        for edge in self._graph.outgoing(concept, RelationType.IS_A):
            parent = edge.target
            for pe in self._graph.outgoing(parent, RelationType.CORRELATES):
                if pe.target not in seen:
                    seen.add(pe.target)
                    props.append((pe.target, edge.confidence * pe.confidence, f"via {parent}"))

        return sorted(props, key=lambda x: x[1], reverse=True)
