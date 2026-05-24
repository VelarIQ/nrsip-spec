"""NRS Analogy Engine — Cross-Domain Structure Mapping.

Implements Gentner's Structure-Mapping Theory for analogical reasoning.
Enables: "What is X like?", "Explain X in terms of Y", knowledge transfer.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("nrs.analogy")

__all__ = [
    "AnalogyEngine",
    "AnalogyResult",
    "ConceptStore",
    "StructureMapper",
    "Concept",
    "Relation",
    "StructureMapping",
]


# ── Data Structures ──────────────────────────────────────────────────────────


@dataclass
class Concept:
    name: str
    domain: str
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    predicate: str
    arguments: List[str]
    is_higher_order: bool = False
    weight: float = 1.0


@dataclass
class StructureMapping:
    source_domain: str
    target_domain: str
    concept_mappings: Dict[str, str] = field(default_factory=dict)
    relation_mappings: List[Tuple[str, str]] = field(default_factory=list)
    structural_score: float = 0.0
    surface_score: float = 0.0
    systematicity_score: float = 0.0
    overall_score: float = 0.0


@dataclass
class AnalogyResult:
    source: str
    target: str
    mapping: Optional[StructureMapping] = None
    explanation: str = ""
    inferences: List[str] = field(default_factory=list)
    confidence: float = 0.0


# ── Stem-based fuzzy matching ────────────────────────────────────────────────

_SUFFIX_RE = re.compile(
    r"(tion|sion|ment|ness|ity|ing|ous|ive|ful|less|able|ible|ence|ance|er|or|ed|ly|es|s)$"
)


def _stem(word: str) -> str:
    """Minimal suffix-stripping stemmer for fuzzy concept lookup."""
    w = word.lower().replace("_", "").replace("-", "")
    if len(w) > 5:
        w = _SUFFIX_RE.sub("", w)
    return w


def _fuzzy_match(query: str, candidates: List[str], threshold: float = 0.5) -> Optional[str]:
    """Return the best candidate matching *query* by stem overlap, or None."""
    q_stem = _stem(query)
    best, best_score = None, threshold
    for c in candidates:
        c_stem = _stem(c)
        if q_stem == c_stem:
            return c
        if q_stem in c_stem or c_stem in q_stem:
            overlap = min(len(q_stem), len(c_stem)) / max(len(q_stem), len(c_stem), 1)
            if overlap > best_score:
                best, best_score = c, overlap
    return best


# ── Concept Store ────────────────────────────────────────────────────────────


class ConceptStore:
    """Pre-loaded analogical domain pairs with concepts and relational structures."""

    def __init__(self) -> None:
        self.concepts: Dict[str, List[Concept]] = defaultdict(list)
        self.relations: Dict[str, List[Relation]] = defaultdict(list)
        self.domain_pairs: List[Tuple[str, str]] = []
        self._load_builtin_domains()

    # -- public helpers -------------------------------------------------------

    def domains(self) -> List[str]:
        """Return all registered domain names."""
        return list(self.concepts.keys())

    def get_concepts(self, domain: str) -> List[Concept]:
        """Return concepts registered under *domain*."""
        return self.concepts.get(domain, [])

    def get_relations(self, domain: str) -> List[Relation]:
        """Return relations registered under *domain*."""
        return self.relations.get(domain, [])

    def paired_domain(self, domain: str) -> Optional[str]:
        """Return the canonical analogy partner for *domain*, if any."""
        for a, b in self.domain_pairs:
            if a == domain:
                return b
            if b == domain:
                return a
        return None

    def resolve_domain(self, name: str) -> Optional[str]:
        """Fuzzy-resolve *name* to a known domain."""
        return _fuzzy_match(name, self.domains())

    def add_domain(
        self,
        domain: str,
        concepts: List[Concept],
        relations: List[Relation],
    ) -> None:
        """Register a new domain with its concepts and relations."""
        self.concepts[domain] = concepts
        self.relations[domain] = relations

    def add_pair(self, domain_a: str, domain_b: str) -> None:
        """Register an analogical domain pair."""
        if (domain_a, domain_b) not in self.domain_pairs and (domain_b, domain_a) not in self.domain_pairs:
            self.domain_pairs.append((domain_a, domain_b))

    # -- builtin knowledge base -----------------------------------------------

    def _add(
        self,
        domain: str,
        concepts: List[Tuple[str, Dict[str, Any]]],
        relations: List[Tuple[str, List[str], bool]],
    ) -> None:
        self.concepts[domain] = [
            Concept(name=n, domain=domain, attributes=a) for n, a in concepts
        ]
        self.relations[domain] = [
            Relation(predicate=p, arguments=args, is_higher_order=ho)
            for p, args, ho in relations
        ]

    def _pair(self, a: str, b: str) -> None:
        self.domain_pairs.append((a, b))

    def _load_builtin_domains(self) -> None:
        # 1. heart_circulatory / pump_plumbing
        self._add("heart_circulatory", [
            ("heart", {"type": "organ", "function": "pump blood"}),
            ("blood", {"type": "fluid", "carries": "oxygen"}),
            ("blood_vessels", {"type": "conduit", "material": "tissue"}),
        ], [
            ("powers", ["heart", "blood_flow"], False),
            ("flows_through", ["blood", "blood_vessels"], False),
            ("delivers", ["blood", "oxygen"], False),
        ])
        self._add("pump_plumbing", [
            ("pump", {"type": "machine", "function": "move water"}),
            ("water", {"type": "fluid", "carries": "minerals"}),
            ("pipes", {"type": "conduit", "material": "metal"}),
        ], [
            ("powers", ["pump", "water_flow"], False),
            ("flows_through", ["water", "pipes"], False),
            ("delivers", ["water", "minerals"], False),
        ])
        self._pair("heart_circulatory", "pump_plumbing")

        # 2. brain_nervous / computer
        self._add("brain_nervous", [
            ("brain", {"type": "organ", "function": "process thoughts"}),
            ("neurons", {"type": "cell", "count": "86 billion"}),
            ("synapses", {"type": "junction", "function": "signal transfer"}),
        ], [
            ("processes", ["brain", "thoughts"], False),
            ("transmit", ["neurons", "signals"], False),
            ("connect", ["synapses", "neurons"], False),
        ])
        self._add("computer", [
            ("cpu", {"type": "chip", "function": "process data"}),
            ("wires", {"type": "conductor", "material": "copper"}),
            ("bus", {"type": "junction", "function": "data transfer"}),
        ], [
            ("processes", ["cpu", "data"], False),
            ("transmit", ["wires", "electricity"], False),
            ("connect", ["bus", "components"], False),
        ])
        self._pair("brain_nervous", "computer")

        # 3. atom / solar_system
        self._add("atom", [
            ("nucleus", {"type": "core", "charge": "positive"}),
            ("electrons", {"type": "particle", "charge": "negative"}),
            ("electron_cloud", {"type": "region", "probability": "orbital"}),
        ], [
            ("attracts", ["nucleus", "electrons"], False),
            ("orbit", ["electrons", "nucleus"], False),
            ("binds", ["nuclear_force", "protons"], True),
        ])
        self._add("solar_system", [
            ("sun", {"type": "star", "mass": "central"}),
            ("planets", {"type": "body", "trajectory": "elliptical"}),
            ("orbital_paths", {"type": "region", "shape": "ellipse"}),
        ], [
            ("attracts", ["sun", "planets"], False),
            ("orbit", ["planets", "sun"], False),
            ("binds", ["gravity", "system"], True),
        ])
        self._pair("atom", "solar_system")

        # 4. cell / factory
        self._add("cell", [
            ("cell_nucleus", {"type": "organelle", "function": "control center"}),
            ("mitochondria", {"type": "organelle", "function": "energy"}),
            ("ribosomes", {"type": "organelle", "function": "protein synthesis"}),
            ("cell_membrane", {"type": "boundary", "function": "selective barrier"}),
        ], [
            ("controls", ["cell_nucleus", "cell_functions"], False),
            ("provides_energy", ["mitochondria", "cell"], False),
            ("produces", ["ribosomes", "proteins"], False),
            ("regulates_entry", ["cell_membrane", "molecules"], False),
        ])
        self._add("factory", [
            ("management", {"type": "leadership", "function": "decision making"}),
            ("power_plant", {"type": "facility", "function": "energy"}),
            ("assembly_line", {"type": "facility", "function": "production"}),
            ("security_gate", {"type": "boundary", "function": "access control"}),
        ], [
            ("controls", ["management", "operations"], False),
            ("provides_energy", ["power_plant", "factory"], False),
            ("produces", ["assembly_line", "products"], False),
            ("regulates_entry", ["security_gate", "personnel"], False),
        ])
        self._pair("cell", "factory")

        # 5. government / corporation
        self._add("government", [
            ("president", {"type": "leader", "scope": "national"}),
            ("congress", {"type": "legislature", "function": "lawmaking"}),
            ("courts", {"type": "judiciary", "function": "interpretation"}),
        ], [
            ("leads", ["president", "country"], False),
            ("makes", ["congress", "laws"], False),
            ("enforces", ["courts", "laws"], False),
        ])
        self._add("corporation", [
            ("ceo", {"type": "leader", "scope": "company-wide"}),
            ("board", {"type": "governance", "function": "policy"}),
            ("legal_dept", {"type": "department", "function": "compliance"}),
        ], [
            ("leads", ["ceo", "company"], False),
            ("makes", ["board", "policy"], False),
            ("enforces", ["legal_dept", "policy"], False),
        ])
        self._pair("government", "corporation")

        # 6. immune_system / military
        self._add("immune_system", [
            ("white_blood_cells", {"type": "cell", "function": "defense"}),
            ("antibodies", {"type": "protein", "function": "targeting"}),
            ("bone_marrow", {"type": "organ", "function": "cell production"}),
        ], [
            ("fight", ["white_blood_cells", "pathogens"], False),
            ("target", ["antibodies", "antigens"], False),
            ("produces", ["bone_marrow", "white_blood_cells"], False),
        ])
        self._add("military", [
            ("soldiers", {"type": "personnel", "function": "combat"}),
            ("missiles", {"type": "weapon", "function": "targeting"}),
            ("training_base", {"type": "facility", "function": "recruitment"}),
        ], [
            ("fight", ["soldiers", "enemies"], False),
            ("target", ["missiles", "threats"], False),
            ("produces", ["training_base", "soldiers"], False),
        ])
        self._pair("immune_system", "military")

        # 7. ecosystem / economy
        self._add("ecosystem", [
            ("organisms", {"type": "living", "role": "participant"}),
            ("predator", {"type": "consumer", "trophic": "top"}),
            ("decomposers", {"type": "recycler", "function": "nutrient return"}),
        ], [
            ("compete", ["organisms", "resources"], False),
            ("consumes", ["predator", "prey"], False),
            ("recycles", ["decomposers", "dead_matter"], False),
        ])
        self._add("economy", [
            ("companies", {"type": "entity", "role": "participant"}),
            ("monopoly", {"type": "entity", "power": "dominant"}),
            ("bankruptcy_court", {"type": "institution", "function": "asset recovery"}),
        ], [
            ("compete", ["companies", "market_share"], False),
            ("absorbs", ["monopoly", "competitor"], False),
            ("recycles", ["bankruptcy_court", "failed_assets"], False),
        ])
        self._pair("ecosystem", "economy")

        # 8. river / highway
        self._add("river", [
            ("water", {"type": "fluid", "state": "flowing"}),
            ("tributaries", {"type": "branch", "direction": "inward"}),
            ("delta", {"type": "outlet", "pattern": "branching"}),
        ], [
            ("flows_through", ["water", "river_channel"], False),
            ("feed", ["tributaries", "main_river"], False),
            ("disperses", ["delta", "water"], False),
        ])
        self._add("highway", [
            ("traffic", {"type": "flow", "state": "moving"}),
            ("on_ramps", {"type": "branch", "direction": "inward"}),
            ("interchange", {"type": "outlet", "pattern": "branching"}),
        ], [
            ("flows_through", ["traffic", "highway_lanes"], False),
            ("feed", ["on_ramps", "highway"], False),
            ("disperses", ["interchange", "traffic"], False),
        ])
        self._pair("river", "highway")

        # 9. tree / organization
        self._add("tree", [
            ("root", {"type": "anchor", "function": "nutrient absorption"}),
            ("trunk", {"type": "main structure", "function": "support"}),
            ("branches", {"type": "extension", "function": "reach"}),
            ("leaves", {"type": "endpoint", "function": "photosynthesis"}),
        ], [
            ("supports", ["root", "tree"], False),
            ("extend_from", ["branches", "trunk"], False),
            ("produce", ["leaves", "energy"], False),
            ("enables", ["root_system", "growth"], True),
        ])
        self._add("organization", [
            ("founder", {"type": "anchor", "function": "vision"}),
            ("headquarters", {"type": "main structure", "function": "coordination"}),
            ("departments", {"type": "extension", "function": "specialization"}),
            ("employees", {"type": "endpoint", "function": "execution"}),
        ], [
            ("supports", ["founder", "company"], False),
            ("extend_from", ["departments", "headquarters"], False),
            ("produce", ["employees", "output"], False),
            ("enables", ["leadership", "growth"], True),
        ])
        self._pair("tree", "organization")

        # 10. dna / blueprint
        self._add("dna", [
            ("genes", {"type": "sequence", "encodes": "traits"}),
            ("transcription", {"type": "process", "function": "copying"}),
            ("mutations", {"type": "change", "effect": "variation"}),
        ], [
            ("encode", ["genes", "proteins"], False),
            ("copies", ["transcription", "dna_sequence"], False),
            ("alters", ["mutations", "gene_expression"], False),
        ])
        self._add("blueprint", [
            ("specifications", {"type": "document", "encodes": "design"}),
            ("printing", {"type": "process", "function": "reproduction"}),
            ("revisions", {"type": "change", "effect": "modification"}),
        ], [
            ("encode", ["specifications", "components"], False),
            ("copies", ["printing", "blueprint_original"], False),
            ("alters", ["revisions", "design_output"], False),
        ])
        self._pair("dna", "blueprint")

        # 11. electrical_circuit / water_system
        self._add("electrical_circuit", [
            ("battery", {"type": "source", "provides": "voltage"}),
            ("current", {"type": "flow", "unit": "amperes"}),
            ("resistor", {"type": "component", "function": "impede flow"}),
        ], [
            ("drives", ["battery", "current"], False),
            ("flows_through", ["current", "wire"], False),
            ("impedes", ["resistor", "current"], False),
        ])
        self._add("water_system", [
            ("reservoir", {"type": "source", "provides": "pressure"}),
            ("water_flow", {"type": "flow", "unit": "liters_per_sec"}),
            ("valve", {"type": "component", "function": "restrict flow"}),
        ], [
            ("drives", ["reservoir", "water_flow"], False),
            ("flows_through", ["water_flow", "pipe"], False),
            ("impedes", ["valve", "water_flow"], False),
        ])
        self._pair("electrical_circuit", "water_system")

        # 12. memory / library
        self._add("memory", [
            ("memories", {"type": "mental record", "storage": "neural"}),
            ("recall", {"type": "process", "function": "retrieval"}),
            ("forgetting", {"type": "process", "function": "decay"}),
        ], [
            ("stores", ["brain", "memories"], False),
            ("retrieves", ["recall", "memories"], False),
            ("degrades", ["forgetting", "memories"], False),
        ])
        self._add("library", [
            ("books", {"type": "record", "storage": "shelves"}),
            ("catalog_search", {"type": "process", "function": "retrieval"}),
            ("deterioration", {"type": "process", "function": "decay"}),
        ], [
            ("stores", ["library_building", "books"], False),
            ("retrieves", ["catalog_search", "books"], False),
            ("degrades", ["deterioration", "books"], False),
        ])
        self._pair("memory", "library")

        # 13. evolution / market_competition
        self._add("evolution", [
            ("species", {"type": "population", "changes": "over generations"}),
            ("natural_selection", {"type": "mechanism", "selects": "fittest"}),
            ("mutation", {"type": "variation", "source": "random"}),
        ], [
            ("selects", ["natural_selection", "fittest_species"], False),
            ("introduces_variation", ["mutation", "gene_pool"], False),
            ("adapts", ["species", "environment"], False),
        ])
        self._add("market_competition", [
            ("products", {"type": "offering", "changes": "over cycles"}),
            ("consumer_choice", {"type": "mechanism", "selects": "best value"}),
            ("innovation", {"type": "variation", "source": "r_and_d"}),
        ], [
            ("selects", ["consumer_choice", "best_products"], False),
            ("introduces_variation", ["innovation", "product_line"], False),
            ("adapts", ["products", "market_demand"], False),
        ])
        self._pair("evolution", "market_competition")

        # 14. infection / computer_virus
        self._add("infection", [
            ("pathogen", {"type": "agent", "goal": "replication"}),
            ("host_cell", {"type": "target", "function": "hijacked"}),
            ("immune_response", {"type": "defense", "function": "elimination"}),
        ], [
            ("invades", ["pathogen", "host_cell"], False),
            ("replicates_in", ["pathogen", "host_cell"], False),
            ("destroys", ["immune_response", "pathogen"], False),
        ])
        self._add("computer_virus", [
            ("malware", {"type": "agent", "goal": "replication"}),
            ("host_system", {"type": "target", "function": "compromised"}),
            ("antivirus", {"type": "defense", "function": "removal"}),
        ], [
            ("invades", ["malware", "host_system"], False),
            ("replicates_in", ["malware", "host_system"], False),
            ("destroys", ["antivirus", "malware"], False),
        ])
        self._pair("infection", "computer_virus")

        # 15. photosynthesis / solar_panel
        self._add("photosynthesis", [
            ("chlorophyll", {"type": "molecule", "function": "light capture"}),
            ("sunlight", {"type": "energy", "source": "solar"}),
            ("glucose", {"type": "product", "stores": "chemical energy"}),
        ], [
            ("absorbs", ["chlorophyll", "sunlight"], False),
            ("converts", ["chlorophyll", "light_to_chemical_energy"], False),
            ("stores", ["glucose", "energy"], False),
        ])
        self._add("solar_panel", [
            ("photovoltaic_cell", {"type": "device", "function": "light capture"}),
            ("solar_radiation", {"type": "energy", "source": "solar"}),
            ("battery_storage", {"type": "product", "stores": "electrical energy"}),
        ], [
            ("absorbs", ["photovoltaic_cell", "solar_radiation"], False),
            ("converts", ["photovoltaic_cell", "light_to_electrical_energy"], False),
            ("stores", ["battery_storage", "energy"], False),
        ])
        self._pair("photosynthesis", "solar_panel")

        # 16. digestion / recycling
        self._add("digestion", [
            ("stomach", {"type": "organ", "function": "breakdown"}),
            ("enzymes", {"type": "catalyst", "function": "decomposition"}),
            ("nutrients", {"type": "output", "destination": "bloodstream"}),
        ], [
            ("breaks_down", ["stomach", "food"], False),
            ("catalyzes", ["enzymes", "decomposition"], False),
            ("absorbs", ["intestines", "nutrients"], False),
        ])
        self._add("recycling", [
            ("shredder", {"type": "machine", "function": "breakdown"}),
            ("solvents", {"type": "catalyst", "function": "decomposition"}),
            ("raw_materials", {"type": "output", "destination": "manufacturing"}),
        ], [
            ("breaks_down", ["shredder", "waste"], False),
            ("catalyzes", ["solvents", "decomposition"], False),
            ("absorbs", ["processing_plant", "raw_materials"], False),
        ])
        self._pair("digestion", "recycling")

        # 17. seeds / ideas
        self._add("seeds", [
            ("seed", {"type": "origin", "contains": "potential"}),
            ("soil", {"type": "medium", "provides": "nutrients"}),
            ("plant", {"type": "outcome", "grows": "over time"}),
        ], [
            ("germinates_in", ["seed", "soil"], False),
            ("nourishes", ["soil", "seed"], False),
            ("grows_into", ["seed", "plant"], False),
        ])
        self._add("ideas", [
            ("idea", {"type": "origin", "contains": "potential"}),
            ("mind", {"type": "medium", "provides": "creativity"}),
            ("innovation_outcome", {"type": "outcome", "develops": "over time"}),
        ], [
            ("germinates_in", ["idea", "mind"], False),
            ("nourishes", ["mind", "idea"], False),
            ("grows_into", ["idea", "innovation_outcome"], False),
        ])
        self._pair("seeds", "ideas")

        # 18. volcano / pressure_cooker
        self._add("volcano", [
            ("magma", {"type": "substance", "state": "pressurized"}),
            ("tectonic_pressure", {"type": "force", "builds": "gradually"}),
            ("eruption", {"type": "event", "release": "catastrophic"}),
        ], [
            ("builds_pressure", ["tectonic_pressure", "magma_chamber"], False),
            ("contains", ["earth_crust", "magma"], False),
            ("releases", ["eruption", "magma"], False),
        ])
        self._add("pressure_cooker", [
            ("steam", {"type": "substance", "state": "pressurized"}),
            ("heat_source", {"type": "force", "builds": "gradually"}),
            ("valve_release", {"type": "event", "release": "controlled"}),
        ], [
            ("builds_pressure", ["heat_source", "sealed_chamber"], False),
            ("contains", ["sealed_lid", "steam"], False),
            ("releases", ["valve_release", "steam"], False),
        ])
        self._pair("volcano", "pressure_cooker")

        # 19. bone_structure / building_frame
        self._add("bone_structure", [
            ("bones", {"type": "structure", "material": "calcium"}),
            ("joints", {"type": "connector", "allows": "movement"}),
            ("marrow", {"type": "interior", "produces": "blood cells"}),
        ], [
            ("supports", ["bones", "body"], False),
            ("connects", ["joints", "bones"], False),
            ("houses", ["bones", "marrow"], False),
        ])
        self._add("building_frame", [
            ("steel_beams", {"type": "structure", "material": "steel"}),
            ("bolted_joints", {"type": "connector", "allows": "flex"}),
            ("conduits", {"type": "interior", "carries": "utilities"}),
        ], [
            ("supports", ["steel_beams", "building"], False),
            ("connects", ["bolted_joints", "steel_beams"], False),
            ("houses", ["steel_beams", "conduits"], False),
        ])
        self._pair("bone_structure", "building_frame")

        # 20. war / chess
        self._add("war", [
            ("general", {"type": "leader", "function": "strategy"}),
            ("troops", {"type": "units", "function": "execute orders"}),
            ("territory", {"type": "objective", "value": "strategic"}),
        ], [
            ("commands", ["general", "troops"], False),
            ("captures", ["troops", "territory"], False),
            ("sacrifices", ["general", "troops_for_advantage"], True),
        ])
        self._add("chess", [
            ("player", {"type": "leader", "function": "strategy"}),
            ("pieces", {"type": "units", "function": "execute moves"}),
            ("squares", {"type": "objective", "value": "positional"}),
        ], [
            ("commands", ["player", "pieces"], False),
            ("captures", ["pieces", "squares"], False),
            ("sacrifices", ["player", "pieces_for_advantage"], True),
        ])
        self._pair("war", "chess")

        # 21. trial / debate
        self._add("trial", [
            ("prosecutor", {"type": "advocate", "position": "accusing"}),
            ("defense_attorney", {"type": "advocate", "position": "defending"}),
            ("judge", {"type": "arbiter", "function": "ruling"}),
        ], [
            ("presents_case", ["prosecutor", "evidence"], False),
            ("counters", ["defense_attorney", "prosecution_claims"], False),
            ("decides", ["judge", "verdict"], False),
        ])
        self._add("debate", [
            ("proponent", {"type": "advocate", "position": "for"}),
            ("opponent", {"type": "advocate", "position": "against"}),
            ("audience", {"type": "arbiter", "function": "judgment"}),
        ], [
            ("presents_case", ["proponent", "arguments"], False),
            ("counters", ["opponent", "proponent_claims"], False),
            ("decides", ["audience", "winner"], False),
        ])
        self._pair("trial", "debate")

        # 22. weather / mood
        self._add("weather", [
            ("sunshine", {"type": "condition", "valence": "positive"}),
            ("storm", {"type": "condition", "valence": "negative"}),
            ("barometric_pressure", {"type": "driver", "function": "determines state"}),
        ], [
            ("produces", ["sunshine", "warmth"], False),
            ("produces", ["storm", "disruption"], False),
            ("influences", ["barometric_pressure", "weather_state"], True),
        ])
        self._add("mood", [
            ("happiness", {"type": "state", "valence": "positive"}),
            ("anger", {"type": "state", "valence": "negative"}),
            ("hormones", {"type": "driver", "function": "determines state"}),
        ], [
            ("produces", ["happiness", "contentment"], False),
            ("produces", ["anger", "conflict"], False),
            ("influences", ["hormones", "emotional_state"], True),
        ])
        self._pair("weather", "mood")

        # 23. ocean_currents / trade_routes
        self._add("ocean_currents", [
            ("current", {"type": "flow", "driven_by": "temperature differential"}),
            ("gyre", {"type": "pattern", "shape": "circular"}),
            ("upwelling", {"type": "event", "brings": "nutrients"}),
        ], [
            ("distributes", ["current", "heat"], False),
            ("circulates", ["gyre", "water"], False),
            ("enriches", ["upwelling", "surface_waters"], False),
        ])
        self._add("trade_routes", [
            ("shipping_lane", {"type": "flow", "driven_by": "economic demand"}),
            ("trade_network", {"type": "pattern", "shape": "interconnected"}),
            ("port_city", {"type": "event", "brings": "wealth"}),
        ], [
            ("distributes", ["shipping_lane", "goods"], False),
            ("circulates", ["trade_network", "commodities"], False),
            ("enriches", ["port_city", "local_economy"], False),
        ])
        self._pair("ocean_currents", "trade_routes")

        # 24. muscles / engines
        self._add("muscles", [
            ("muscle_fibers", {"type": "actuator", "converts": "chemical to mechanical"}),
            ("atp", {"type": "fuel", "source": "metabolism"}),
            ("fatigue", {"type": "limit", "cause": "depletion"}),
        ], [
            ("converts", ["muscle_fibers", "chemical_to_kinetic_energy"], False),
            ("fuels", ["atp", "muscle_contraction"], False),
            ("limits", ["fatigue", "muscle_output"], False),
        ])
        self._add("engines", [
            ("pistons", {"type": "actuator", "converts": "thermal to mechanical"}),
            ("gasoline", {"type": "fuel", "source": "petroleum"}),
            ("overheating", {"type": "limit", "cause": "excess heat"}),
        ], [
            ("converts", ["pistons", "thermal_to_kinetic_energy"], False),
            ("fuels", ["gasoline", "combustion"], False),
            ("limits", ["overheating", "engine_output"], False),
        ])
        self._pair("muscles", "engines")

        # 25. telescope_scale / microscope_scale
        self._add("telescope_scale", [
            ("telescope", {"type": "instrument", "direction": "outward"}),
            ("galaxy", {"type": "subject", "scale": "astronomical"}),
            ("light_years", {"type": "measure", "magnitude": "vast"}),
        ], [
            ("reveals", ["telescope", "distant_objects"], False),
            ("magnifies", ["telescope", "galaxy"], False),
            ("measures", ["light_years", "cosmic_distance"], False),
        ])
        self._add("microscope_scale", [
            ("microscope", {"type": "instrument", "direction": "inward"}),
            ("cell_structure", {"type": "subject", "scale": "microscopic"}),
            ("nanometers", {"type": "measure", "magnitude": "tiny"}),
        ], [
            ("reveals", ["microscope", "tiny_objects"], False),
            ("magnifies", ["microscope", "cell_structure"], False),
            ("measures", ["nanometers", "molecular_distance"], False),
        ])
        self._pair("telescope_scale", "microscope_scale")

        # 26. democracy / marketplace
        self._add("democracy", [
            ("voters", {"type": "participant", "power": "electoral"}),
            ("candidates", {"type": "option", "compete_for": "votes"}),
            ("election", {"type": "mechanism", "selects": "winner"}),
        ], [
            ("choose", ["voters", "candidates"], False),
            ("compete_for", ["candidates", "votes"], False),
            ("determines", ["election", "leadership"], False),
        ])
        self._add("marketplace", [
            ("consumers", {"type": "participant", "power": "purchasing"}),
            ("products_offered", {"type": "option", "compete_for": "sales"}),
            ("market_forces", {"type": "mechanism", "selects": "survivors"}),
        ], [
            ("choose", ["consumers", "products_offered"], False),
            ("compete_for", ["products_offered", "revenue"], False),
            ("determines", ["market_forces", "winners"], False),
        ])
        self._pair("democracy", "marketplace")

        # 27. neural_network / highway_system
        self._add("neural_network", [
            ("nodes", {"type": "unit", "function": "computation"}),
            ("connections", {"type": "link", "property": "weighted"}),
            ("activation", {"type": "signal", "function": "propagation"}),
        ], [
            ("transmit", ["connections", "activation"], False),
            ("aggregates", ["nodes", "inputs"], False),
            ("strengthens", ["learning", "connections"], True),
        ])
        self._add("highway_system", [
            ("intersections", {"type": "unit", "function": "routing"}),
            ("road_segments", {"type": "link", "property": "capacity-limited"}),
            ("vehicles", {"type": "signal", "function": "transport"}),
        ], [
            ("transmit", ["road_segments", "vehicles"], False),
            ("aggregates", ["intersections", "traffic_flows"], False),
            ("strengthens", ["expansion", "road_segments"], True),
        ])
        self._pair("neural_network", "highway_system")

        # 28. forest_fire / epidemic
        self._add("forest_fire", [
            ("fire", {"type": "agent", "behavior": "spreading"}),
            ("dry_brush", {"type": "fuel", "enables": "propagation"}),
            ("firebreak", {"type": "barrier", "function": "containment"}),
        ], [
            ("spreads_through", ["fire", "dry_brush"], False),
            ("consumes", ["fire", "fuel_source"], False),
            ("blocks", ["firebreak", "fire"], False),
        ])
        self._add("epidemic", [
            ("disease", {"type": "agent", "behavior": "spreading"}),
            ("susceptible_population", {"type": "fuel", "enables": "transmission"}),
            ("quarantine", {"type": "barrier", "function": "containment"}),
        ], [
            ("spreads_through", ["disease", "susceptible_population"], False),
            ("consumes", ["disease", "host_health"], False),
            ("blocks", ["quarantine", "disease"], False),
        ])
        self._pair("forest_fire", "epidemic")

        # 29. pregnancy / project_development
        self._add("pregnancy", [
            ("embryo", {"type": "developing entity", "stage": "early"}),
            ("gestation", {"type": "process", "duration": "9 months"}),
            ("birth", {"type": "milestone", "marks": "completion"}),
        ], [
            ("develops_during", ["embryo", "gestation"], False),
            ("nourishes", ["placenta", "embryo"], False),
            ("culminates_in", ["gestation", "birth"], False),
        ])
        self._add("project_development", [
            ("prototype", {"type": "developing entity", "stage": "early"}),
            ("development_cycle", {"type": "process", "duration": "months"}),
            ("launch", {"type": "milestone", "marks": "completion"}),
        ], [
            ("develops_during", ["prototype", "development_cycle"], False),
            ("nourishes", ["funding", "prototype"], False),
            ("culminates_in", ["development_cycle", "launch"], False),
        ])
        self._pair("pregnancy", "project_development")

        # 30. breathing / tides
        self._add("breathing", [
            ("lungs", {"type": "organ", "function": "gas exchange"}),
            ("inhalation", {"type": "phase", "direction": "inward"}),
            ("exhalation", {"type": "phase", "direction": "outward"}),
        ], [
            ("draws_in", ["inhalation", "air"], False),
            ("expels", ["exhalation", "carbon_dioxide"], False),
            ("rhythmically_alternates", ["inhalation", "exhalation"], True),
        ])
        self._add("tides", [
            ("ocean_body", {"type": "body", "function": "water cycling"}),
            ("high_tide", {"type": "phase", "direction": "inward"}),
            ("low_tide", {"type": "phase", "direction": "outward"}),
        ], [
            ("draws_in", ["high_tide", "water"], False),
            ("expels", ["low_tide", "water"], False),
            ("rhythmically_alternates", ["high_tide", "low_tide"], True),
        ])
        self._pair("breathing", "tides")

        # 31. language / music
        self._add("language", [
            ("words", {"type": "unit", "carries": "meaning"}),
            ("grammar", {"type": "structure", "governs": "arrangement"}),
            ("sentence", {"type": "composition", "expresses": "thought"}),
        ], [
            ("compose", ["words", "sentence"], False),
            ("governs", ["grammar", "word_arrangement"], False),
            ("conveys", ["sentence", "meaning"], False),
        ])
        self._add("music", [
            ("notes", {"type": "unit", "carries": "tone"}),
            ("harmony_rules", {"type": "structure", "governs": "arrangement"}),
            ("melody", {"type": "composition", "expresses": "emotion"}),
        ], [
            ("compose", ["notes", "melody"], False),
            ("governs", ["harmony_rules", "note_arrangement"], False),
            ("conveys", ["melody", "emotion"], False),
        ])
        self._pair("language", "music")

        # 32. map / model
        self._add("map", [
            ("map_features", {"type": "representation", "of": "terrain"}),
            ("scale", {"type": "ratio", "connects": "map to territory"}),
            ("legend", {"type": "key", "translates": "symbols"}),
        ], [
            ("represents", ["map_features", "territory"], False),
            ("reduces", ["scale", "complexity"], False),
            ("interprets", ["legend", "map_features"], False),
        ])
        self._add("model", [
            ("parameters", {"type": "representation", "of": "system"}),
            ("abstraction_level", {"type": "ratio", "connects": "model to reality"}),
            ("documentation", {"type": "key", "translates": "variables"}),
        ], [
            ("represents", ["parameters", "real_system"], False),
            ("reduces", ["abstraction_level", "complexity"], False),
            ("interprets", ["documentation", "parameters"], False),
        ])
        self._pair("map", "model")

        # ── Cross-domain analogy expansions ──────────────────────────────

        # 33. electricity / water_flow
        self._add("electricity", [
            ("current", {"type": "flow", "unit": "amperes", "carries": "charge"}),
            ("conductor", {"type": "medium", "function": "allows flow"}),
            ("insulator", {"type": "barrier", "function": "blocks flow"}),
            ("voltage", {"type": "potential", "drives": "current"}),
        ], [
            ("flows_through", ["current", "conductor"], False),
            ("blocked_by", ["current", "insulator"], False),
            ("drives", ["voltage", "current"], False),
            ("measured_in", ["current", "amperes"], False),
        ])
        self._add("water_flow", [
            ("flow_rate", {"type": "flow", "unit": "liters_per_second", "carries": "fluid"}),
            ("pipe", {"type": "medium", "function": "channels flow"}),
            ("dam", {"type": "barrier", "function": "blocks flow"}),
            ("pressure", {"type": "potential", "drives": "flow"}),
        ], [
            ("flows_through", ["flow_rate", "pipe"], False),
            ("blocked_by", ["flow_rate", "dam"], False),
            ("drives", ["pressure", "flow_rate"], False),
            ("measured_in", ["flow_rate", "liters_per_second"], False),
        ])
        self._pair("electricity", "water_flow")

        # 34. evolution_process / machine_learning_process
        self._add("evolution_process", [
            ("variation", {"type": "mechanism", "source": "mutation"}),
            ("selection", {"type": "mechanism", "selects": "fittest"}),
            ("inheritance", {"type": "mechanism", "preserves": "traits"}),
            ("fitness", {"type": "measure", "evaluates": "adaptation"}),
        ], [
            ("driven_by", ["adaptation", "selection"], False),
            ("produces", ["selection", "adaptation"], False),
            ("requires", ["evolution", "variation"], False),
            ("measured_by", ["adaptation", "fitness"], False),
        ])
        self._add("machine_learning_process", [
            ("data_augmentation", {"type": "mechanism", "source": "transforms"}),
            ("optimization", {"type": "mechanism", "selects": "best_params"}),
            ("weight_persistence", {"type": "mechanism", "preserves": "parameters"}),
            ("accuracy", {"type": "measure", "evaluates": "generalization"}),
        ], [
            ("driven_by", ["model_improvement", "optimization"], False),
            ("produces", ["optimization", "trained_model"], False),
            ("requires", ["training", "data_augmentation"], False),
            ("measured_by", ["generalization", "accuracy"], False),
        ])
        self._pair("evolution_process", "machine_learning_process")

        # 35. immune_defense / cybersecurity_defense
        self._add("immune_defense", [
            ("pathogen_detector", {"type": "sensor", "function": "threat detection"}),
            ("antibody_response", {"type": "response", "function": "neutralization"}),
            ("immune_memory", {"type": "memory", "function": "recall past infections"}),
            ("adaptive_immunity", {"type": "adaptation", "function": "evolve defenses"}),
        ], [
            ("detects", ["pathogen_detector", "pathogen"], False),
            ("produces", ["immune_system_core", "antibody_response"], False),
            ("remembers", ["immune_memory", "past_infections"], False),
            ("adapts_to", ["adaptive_immunity", "new_threats"], False),
        ])
        self._add("cybersecurity_defense", [
            ("intrusion_detector", {"type": "sensor", "function": "threat detection"}),
            ("alert_response", {"type": "response", "function": "incident handling"}),
            ("threat_database", {"type": "memory", "function": "recall attack patterns"}),
            ("adaptive_firewall", {"type": "adaptation", "function": "evolve rules"}),
        ], [
            ("detects", ["intrusion_detector", "threat"], False),
            ("produces", ["security_system", "alert_response"], False),
            ("remembers", ["threat_database", "attack_patterns"], False),
            ("adapts_to", ["adaptive_firewall", "new_exploits"], False),
        ])
        self._pair("immune_defense", "cybersecurity_defense")

        # 36. neural_net_architecture / brain_architecture
        self._add("neural_net_architecture", [
            ("layers", {"type": "structure", "function": "hierarchical processing"}),
            ("weights", {"type": "parameter", "adjusted_by": "learning"}),
            ("activation_fn", {"type": "function", "role": "nonlinear transform"}),
            ("backpropagation", {"type": "process", "function": "error correction"}),
        ], [
            ("processes", ["layers", "signals"], False),
            ("adjusts", ["backpropagation", "weights"], False),
            ("propagates", ["activation_fn", "information"], False),
            ("learns_from", ["network", "examples"], False),
        ])
        self._add("brain_architecture", [
            ("cortical_layers", {"type": "structure", "function": "hierarchical processing"}),
            ("synaptic_strength", {"type": "parameter", "adjusted_by": "experience"}),
            ("neurotransmitter", {"type": "function", "role": "signal modulation"}),
            ("hebbian_learning", {"type": "process", "function": "connection strengthening"}),
        ], [
            ("processes", ["cortical_layers", "stimuli"], False),
            ("adjusts", ["hebbian_learning", "synaptic_strength"], False),
            ("propagates", ["neurotransmitter", "signals"], False),
            ("learns_from", ["brain", "experience"], False),
        ])
        self._pair("neural_net_architecture", "brain_architecture")

        # 37. ecosystem_dynamics / economy_dynamics
        self._add("ecosystem_dynamics", [
            ("producers_eco", {"type": "role", "function": "energy creation"}),
            ("consumers_eco", {"type": "role", "function": "energy consumption"}),
            ("decomposers_eco", {"type": "role", "function": "nutrient recycling"}),
            ("equilibrium", {"type": "state", "maintained_by": "feedback loops"}),
        ], [
            ("contains", ["ecosystem_web", "species"], False),
            ("transfers", ["food_chain", "energy"], False),
            ("maintains", ["feedback_loops", "balance"], False),
            ("disrupted_by", ["pollution", "equilibrium"], False),
        ])
        self._add("economy_dynamics", [
            ("producers_econ", {"type": "role", "function": "goods creation"}),
            ("consumers_econ", {"type": "role", "function": "goods consumption"}),
            ("recyclers_econ", {"type": "role", "function": "asset recovery"}),
            ("market_equilibrium", {"type": "state", "maintained_by": "price signals"}),
        ], [
            ("contains", ["market", "firms"], False),
            ("transfers", ["supply_chain", "value"], False),
            ("maintains", ["price_mechanism", "balance"], False),
            ("disrupted_by", ["crisis", "market_equilibrium"], False),
        ])
        self._pair("ecosystem_dynamics", "economy_dynamics")

        # 38. atom_structure / solar_system_structure (richer than pair #3)
        self._add("atom_structure", [
            ("nucleus_core", {"type": "center", "charge": "positive", "mass": "concentrated"}),
            ("electron_cloud", {"type": "orbiting body", "charge": "negative"}),
            ("orbital_shell", {"type": "path", "shape": "probabilistic"}),
            ("nuclear_force", {"type": "binding", "strength": "strong"}),
        ], [
            ("attracts", ["nucleus_core", "electron_cloud"], False),
            ("orbits", ["electron_cloud", "nucleus_core"], False),
            ("binds", ["nuclear_force", "nucleus_core"], True),
            ("emits", ["atom_entity", "radiation"], False),
            ("absorbs", ["atom_entity", "energy"], False),
        ])
        self._add("solar_system_structure", [
            ("star_core", {"type": "center", "mass": "dominant", "energy": "radiating"}),
            ("planetary_bodies", {"type": "orbiting body", "trajectory": "elliptical"}),
            ("orbital_path", {"type": "path", "shape": "elliptical"}),
            ("gravitational_force", {"type": "binding", "strength": "universal"}),
        ], [
            ("attracts", ["star_core", "planetary_bodies"], False),
            ("orbits", ["planetary_bodies", "star_core"], False),
            ("binds", ["gravitational_force", "star_core"], True),
            ("emits", ["star_core", "light"], False),
            ("absorbs", ["planetary_bodies", "radiation"], False),
        ])
        self._pair("atom_structure", "solar_system_structure")

        # 39. traffic_flow / information_flow
        self._add("traffic_flow", [
            ("vehicles_flow", {"type": "unit", "moves_through": "roads"}),
            ("intersection_node", {"type": "junction", "function": "routing"}),
            ("congestion", {"type": "bottleneck", "cause": "excess demand"}),
            ("traffic_signal", {"type": "control", "function": "flow regulation"}),
        ], [
            ("flows_through", ["vehicles_flow", "road_network"], False),
            ("routes_at", ["intersection_node", "vehicles_flow"], False),
            ("impedes", ["congestion", "vehicles_flow"], False),
            ("regulates", ["traffic_signal", "vehicles_flow"], False),
        ])
        self._add("information_flow", [
            ("data_packets", {"type": "unit", "moves_through": "network"}),
            ("router_node", {"type": "junction", "function": "routing"}),
            ("bandwidth_limit", {"type": "bottleneck", "cause": "capacity constraint"}),
            ("protocol", {"type": "control", "function": "flow regulation"}),
        ], [
            ("flows_through", ["data_packets", "network"], False),
            ("routes_at", ["router_node", "data_packets"], False),
            ("impedes", ["bandwidth_limit", "data_packets"], False),
            ("regulates", ["protocol", "data_packets"], False),
        ])
        self._pair("traffic_flow", "information_flow")

        # 40. blood_flow / logistics
        self._add("blood_flow", [
            ("blood_cells", {"type": "carrier", "transports": "oxygen"}),
            ("arteries", {"type": "channel", "direction": "outward"}),
            ("veins", {"type": "channel", "direction": "return"}),
            ("heart_pump", {"type": "driver", "function": "circulation"}),
        ], [
            ("transports", ["blood_cells", "oxygen"], False),
            ("delivers_via", ["arteries", "blood_cells"], False),
            ("returns_via", ["veins", "blood_cells"], False),
            ("powers", ["heart_pump", "circulation"], False),
        ])
        self._add("logistics", [
            ("trucks", {"type": "carrier", "transports": "goods"}),
            ("delivery_routes", {"type": "channel", "direction": "outward"}),
            ("return_routes", {"type": "channel", "direction": "return"}),
            ("distribution_center", {"type": "driver", "function": "coordination"}),
        ], [
            ("transports", ["trucks", "goods"], False),
            ("delivers_via", ["delivery_routes", "trucks"], False),
            ("returns_via", ["return_routes", "trucks"], False),
            ("powers", ["distribution_center", "supply_chain"], False),
        ])
        self._pair("blood_flow", "logistics")

        # 41. healthcare / education
        self._add("healthcare", [
            ("doctor", {"role": "healer", "training": "medical_school", "workplace": "hospital"}),
            ("patient", {"role": "recipient", "condition": "illness", "needs": "treatment"}),
            ("nurse", {"role": "caregiver", "training": "nursing_school", "workplace": "hospital"}),
            ("hospital", {"type": "facility", "purpose": "healing", "contains": "departments"}),
            ("diagnosis", {"type": "process", "input": "symptoms", "output": "condition"}),
            ("treatment", {"type": "process", "input": "diagnosis", "output": "recovery"}),
        ], [
            ("treats", ["doctor", "patient"], False),
            ("diagnoses", ["doctor", "patient"], False),
            ("cares_for", ["nurse", "patient"], False),
            ("houses", ["hospital", "doctor"], False),
            ("precedes", ["diagnosis", "treatment"], False),
        ])
        self._add("education", [
            ("teacher", {"role": "instructor", "training": "education", "workplace": "school"}),
            ("student", {"role": "learner", "activity": "studying", "workplace": "school"}),
            ("school", {"type": "institution", "purpose": "learning"}),
            ("curriculum", {"type": "plan", "contains": "subjects"}),
            ("exam", {"type": "assessment", "measures": "knowledge"}),
        ], [
            ("teaches", ["teacher", "student"], False),
            ("attends", ["student", "school"], False),
            ("follows", ["teacher", "curriculum"], False),
            ("tests", ["exam", "student"], False),
        ])
        self._pair("healthcare", "education")

        # 42. lock_key / author_book
        self._add("lock_key", [
            ("lock", {"type": "mechanism", "function": "secure", "state": "closed"}),
            ("key", {"type": "tool", "function": "unlock", "unique_to": "lock"}),
            ("door", {"type": "barrier", "controlled_by": "lock"}),
        ], [
            ("opens", ["key", "lock"], False),
            ("secures", ["lock", "door"], False),
            ("fits", ["key", "lock"], False),
            ("grants_access", ["key", "door"], False),
        ])

        # 42b. password_account (security analogy partner for lock_key)
        self._add("password_account", [
            ("password", {"type": "mechanism", "function": "authenticate", "state": "secret"}),
            ("account", {"type": "resource", "function": "access", "protected_by": "password"}),
            ("login", {"type": "barrier", "controlled_by": "password"}),
        ], [
            ("opens", ["password", "account"], False),
            ("secures", ["password", "login"], False),
            ("fits", ["password", "account"], False),
            ("grants_access", ["password", "account"], False),
        ])
        self._pair("lock_key", "password_account")
        self._add("author_book", [
            ("author", {"type": "creator", "function": "write", "produces": "book"}),
            ("book", {"type": "artifact", "function": "convey_ideas", "created_by": "author"}),
            ("reader", {"type": "consumer", "function": "interpret"}),
        ], [
            ("writes", ["author", "book"], False),
            ("unlocks_meaning", ["book", "reader"], False),
            ("creates", ["author", "book"], False),
        ])
        self._pair("lock_key", "author_book")

        # 43. artist_painting / chef_restaurant
        self._add("artist_painting", [
            ("artist", {"type": "creator", "medium": "visual", "workplace": "studio"}),
            ("painting", {"type": "artifact", "medium": "canvas", "expresses": "vision"}),
            ("gallery", {"type": "venue", "purpose": "exhibition"}),
        ], [
            ("creates", ["artist", "painting"], False),
            ("exhibits_in", ["painting", "gallery"], False),
            ("expresses", ["artist", "vision"], False),
        ])
        self._add("chef_restaurant", [
            ("chef", {"type": "creator", "medium": "culinary", "workplace": "kitchen"}),
            ("dish", {"type": "artifact", "medium": "ingredients", "expresses": "flavor"}),
            ("restaurant", {"type": "venue", "purpose": "dining"}),
        ], [
            ("creates", ["chef", "dish"], False),
            ("serves_in", ["dish", "restaurant"], False),
            ("expresses", ["chef", "flavor"], False),
        ])
        self._pair("artist_painting", "chef_restaurant")

        logger.debug(
            "ConceptStore loaded %d domains, %d pairs",
            len(self.concepts),
            len(self.domain_pairs),
        )


# ── Structure Mapper ─────────────────────────────────────────────────────────


class StructureMapper:
    """Implements Gentner's structure-mapping algorithm.

    Scores candidate analogies by structural alignment of relational
    systems between a source and target domain.
    """

    STRUCTURAL_WEIGHT = 0.5
    SYSTEMATICITY_WEIGHT = 0.3
    SURFACE_WEIGHT = 0.2
    HIGHER_ORDER_BONUS = 2.0

    def __init__(self, store: ConceptStore) -> None:
        self._store = store

    def map_domains(self, source: str, target: str) -> StructureMapping:
        """Compute the full structure mapping between *source* and *target* domains.

        Returns a :class:`StructureMapping` with concept/relation alignments
        and composite scores.
        """
        src_rels = self._store.get_relations(source)
        tgt_rels = self._store.get_relations(target)
        src_concepts = self._store.get_concepts(source)
        tgt_concepts = self._store.get_concepts(target)

        if not src_rels or not tgt_rels:
            return StructureMapping(source_domain=source, target_domain=target)

        concept_mappings: Dict[str, str] = {}
        relation_mappings: List[Tuple[str, str]] = []
        matched = 0
        ho_matched = 0
        total_weight = 0.0

        for sr in src_rels:
            weight = self.HIGHER_ORDER_BONUS if sr.is_higher_order else 1.0
            total_weight += weight
            for tr in tgt_rels:
                if sr.predicate == tr.predicate:
                    relation_mappings.append(
                        (f"{sr.predicate}({','.join(sr.arguments)})",
                         f"{tr.predicate}({','.join(tr.arguments)})")
                    )
                    matched += weight
                    if sr.is_higher_order:
                        ho_matched += 1
                    for sa, ta in zip(sr.arguments, tr.arguments):
                        if sa not in concept_mappings:
                            concept_mappings[sa] = ta
                    break

        structural = matched / total_weight if total_weight else 0.0

        systematicity = self._systematicity(src_rels, tgt_rels, concept_mappings)

        surface = self._surface_similarity(src_concepts, tgt_concepts, concept_mappings)

        overall = (
            self.STRUCTURAL_WEIGHT * structural
            + self.SYSTEMATICITY_WEIGHT * systematicity
            + self.SURFACE_WEIGHT * surface
        )

        return StructureMapping(
            source_domain=source,
            target_domain=target,
            concept_mappings=concept_mappings,
            relation_mappings=relation_mappings,
            structural_score=round(structural, 4),
            surface_score=round(surface, 4),
            systematicity_score=round(systematicity, 4),
            overall_score=round(overall, 4),
        )

    # -- scoring helpers ------------------------------------------------------

    def _systematicity(
        self,
        src_rels: List[Relation],
        tgt_rels: List[Relation],
        concept_map: Dict[str, str],
    ) -> float:
        """Measure how many *connected* relation chains are preserved.

        A relation is "connected" when one of its arguments also appears as an
        argument in another matched relation.  Longer chains indicate deeper
        systematic structure.
        """
        if not concept_map:
            return 0.0

        src_predicates = {r.predicate for r in src_rels}
        tgt_predicates = {r.predicate for r in tgt_rels}
        shared = src_predicates & tgt_predicates
        if not shared:
            return 0.0

        mapped_args: Set[str] = set(concept_map.keys())
        connected = 0
        for r in src_rels:
            if r.predicate in shared:
                if mapped_args & set(r.arguments):
                    connected += 1
        return min(connected / max(len(src_rels), 1), 1.0)

    def _surface_similarity(
        self,
        src_concepts: List[Concept],
        tgt_concepts: List[Concept],
        concept_map: Dict[str, str],
    ) -> float:
        """Score surface-level attribute overlap between mapped concept pairs."""
        if not concept_map or not src_concepts or not tgt_concepts:
            return 0.0

        src_by_name = {c.name: c for c in src_concepts}
        tgt_by_name = {c.name: c for c in tgt_concepts}
        total, shared = 0, 0

        for sc_name, tc_name in concept_map.items():
            sc = src_by_name.get(sc_name)
            tc = tgt_by_name.get(tc_name)
            if not sc or not tc:
                continue
            all_keys = set(sc.attributes) | set(tc.attributes)
            if not all_keys:
                continue
            total += len(all_keys)
            for k in all_keys:
                if k in sc.attributes and k in tc.attributes:
                    if sc.attributes[k] == tc.attributes[k]:
                        shared += 1
                    else:
                        shared += 0.25

        return shared / total if total else 0.0


# ── Natural-language generation helpers ──────────────────────────────────────

_NICE_NAME_RE = re.compile(r"[_\-]+")


def _nice(name: str) -> str:
    """Turn 'blood_vessels' into 'blood vessels'."""
    return _NICE_NAME_RE.sub(" ", name)


def _a_or_an(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def _build_explanation(mapping: StructureMapping, store: ConceptStore) -> str:
    """Produce a human-readable explanation of an analogy."""
    src = _nice(mapping.source_domain)
    tgt = _nice(mapping.target_domain)

    src_rels = store.get_relations(mapping.source_domain)
    tgt_rels = store.get_relations(mapping.target_domain)

    src_by_pred = {r.predicate: r for r in src_rels}
    tgt_by_pred = {r.predicate: r for r in tgt_rels}

    shared_preds = [p for p in src_by_pred if p in tgt_by_pred]

    if not shared_preds:
        return f"{src.title()} shares structural similarity with {tgt}."

    clauses: List[str] = []
    for pred in shared_preds[:3]:
        sr = src_by_pred[pred]
        tr = tgt_by_pred[pred]
        src_subj = _nice(sr.arguments[0]) if sr.arguments else src
        src_obj = _nice(sr.arguments[1]) if len(sr.arguments) > 1 else ""
        tgt_subj = _nice(tr.arguments[0]) if tr.arguments else tgt
        tgt_obj = _nice(tr.arguments[1]) if len(tr.arguments) > 1 else ""
        verb = _nice(pred)
        if src_obj and tgt_obj:
            clauses.append(
                f"just as {src_subj} {verb} {src_obj}, "
                f"{tgt_subj} {verb} {tgt_obj}"
            )
        else:
            clauses.append(
                f"{src_subj} {verb} in the same way {tgt_subj} {verb}"
            )

    opening = f"{src.title()} is like {tgt} \u2014 "
    body = "; and ".join(clauses) + "."
    return opening + body


def _build_inferences(
    mapping: StructureMapping, store: ConceptStore
) -> List[str]:
    """Generate specific transfer inferences from an analogy mapping."""
    inferences: List[str] = []
    src_rels = store.get_relations(mapping.source_domain)
    tgt_rels = store.get_relations(mapping.target_domain)
    tgt_preds = {r.predicate for r in tgt_rels}

    for sr in src_rels:
        if sr.predicate not in tgt_preds:
            mapped_args = [
                mapping.concept_mappings.get(a, _nice(a)) for a in sr.arguments
            ]
            inferences.append(
                f"If {_nice(mapping.source_domain)} exhibits "
                f"'{_nice(sr.predicate)}' between {_nice(sr.arguments[0])} and "
                f"{_nice(sr.arguments[-1])}, then {_nice(mapping.target_domain)} "
                f"may exhibit an analogous '{_nice(sr.predicate)}' between "
                f"{_nice(mapped_args[0])} and {_nice(mapped_args[-1])}."
            )

    if not inferences:
        for sc, tc in list(mapping.concept_mappings.items())[:2]:
            inferences.append(
                f"Properties of {_nice(sc)} in {_nice(mapping.source_domain)} "
                f"likely have counterparts for {_nice(tc)} in "
                f"{_nice(mapping.target_domain)}."
            )

    return inferences


# ── Analogy Engine ───────────────────────────────────────────────────────────


class AnalogyEngine:
    """High-level analogical reasoning interface.

    Combines :class:`ConceptStore` and :class:`StructureMapper` to answer
    queries like "What is X like?" and "Explain X in terms of Y".
    """

    def __init__(self, store: Optional[ConceptStore] = None) -> None:
        self._store = store or ConceptStore()
        self._mapper = StructureMapper(self._store)
        self._cache: Dict[Tuple[str, str], StructureMapping] = {}

    # -- public API -----------------------------------------------------------

    def find_analogy(
        self, concept: str, target_domain: str = ""
    ) -> AnalogyResult:
        """Find the best analogy for *concept*.

        If *target_domain* is given, compare against that domain specifically.
        Otherwise, search all domains for the strongest structural match.

        Returns an :class:`AnalogyResult` with mapping, explanation, and
        inferences.
        """
        source_domain = self._domain_of(concept)
        if not source_domain:
            semantic_result = self.find_analogy_semantic(concept, target_domain)
            if semantic_result:
                return semantic_result
            return AnalogyResult(
                source=concept,
                target=target_domain or "unknown",
                explanation=f"No domain found containing '{concept}'.",
            )

        if target_domain:
            resolved = self._store.resolve_domain(target_domain) or target_domain
            return self._build_result(source_domain, resolved)

        best: Optional[AnalogyResult] = None
        for domain in self._store.domains():
            if domain == source_domain:
                continue
            result = self._build_result(source_domain, domain)
            if best is None or result.confidence > best.confidence:
                best = result

        if best and best.confidence > 0.0:
            return best

        semantic_result = self.find_analogy_semantic(concept)
        if semantic_result:
            return semantic_result

        return best or AnalogyResult(
            source=concept,
            target="none",
            explanation="No suitable analogy found.",
        )

    def explain_by_analogy(self, concept: str, familiar_domain: str) -> str:
        """Return a natural-language explanation of *concept* using *familiar_domain*.

        Example output:
            "Think of DNA as a blueprint: genes encode instructions for
             building proteins, much like specifications encode instructions
             for building components."
        """
        source_domain = self._domain_of(concept)
        target = self._store.resolve_domain(familiar_domain) or familiar_domain

        if not source_domain:
            return f"Unable to locate '{concept}' in the knowledge base."

        mapping = self._get_mapping(source_domain, target)

        src_rels = self._store.get_relations(source_domain)
        tgt_rels = self._store.get_relations(target)
        src_by_pred = {r.predicate: r for r in src_rels}
        tgt_by_pred = {r.predicate: r for r in tgt_rels}
        shared = [p for p in src_by_pred if p in tgt_by_pred]

        src_nice = _nice(source_domain)
        tgt_nice = _nice(target)

        if not shared:
            return (
                f"Think of {src_nice} as {_a_or_an(tgt_nice)} {tgt_nice}: "
                f"both share a similar underlying structure."
            )

        clauses: List[str] = []
        for pred in shared[:3]:
            sr = src_by_pred[pred]
            tr = tgt_by_pred[pred]
            verb = _nice(pred)
            if len(sr.arguments) >= 2 and len(tr.arguments) >= 2:
                clauses.append(
                    f"{_nice(sr.arguments[0])} {verb} {_nice(sr.arguments[1])} "
                    f"in {src_nice}, much like "
                    f"{_nice(tr.arguments[0])} {verb} {_nice(tr.arguments[1])} "
                    f"in {tgt_nice}"
                )
            else:
                s_args = " and ".join(_nice(a) for a in sr.arguments)
                t_args = " and ".join(_nice(a) for a in tr.arguments)
                clauses.append(
                    f"{s_args} {verb} in {src_nice}, much like "
                    f"{t_args} {verb} in {tgt_nice}"
                )

        opening = f"Think of {src_nice} as {_a_or_an(tgt_nice)} {tgt_nice}: "
        body = "; ".join(clauses) + "."
        return opening + body

    def transfer_inference(
        self, source: str, source_property: str, target: str
    ) -> str:
        """If *source* has *source_property*, infer the analogous property for *target*.

        Returns a natural-language inference statement.
        """
        src_domain = self._domain_of(source)
        tgt_domain = self._domain_of(target)

        if not src_domain or not tgt_domain:
            missing = source if not src_domain else target
            return f"Cannot resolve '{missing}' to a known domain."

        mapping = self._get_mapping(src_domain, tgt_domain)
        mapped_target = mapping.concept_mappings.get(source, _nice(target))

        tgt_rels = self._store.get_relations(tgt_domain)
        prop_stem = _stem(source_property)

        for tr in tgt_rels:
            if _stem(tr.predicate) == prop_stem:
                t_args = " and ".join(_nice(a) for a in tr.arguments)
                return (
                    f"Since {_nice(source)} exhibits '{_nice(source_property)}' "
                    f"in {_nice(src_domain)}, the analogous property in "
                    f"{_nice(tgt_domain)} is '{_nice(tr.predicate)}' "
                    f"involving {t_args}."
                )

        src_rels = self._store.get_relations(src_domain)
        for sr in src_rels:
            if _stem(sr.predicate) == prop_stem:
                mapped_args = [
                    _nice(mapping.concept_mappings.get(a, a))
                    for a in sr.arguments
                ]
                return (
                    f"Since {_nice(source)} exhibits '{_nice(source_property)}' "
                    f"in {_nice(src_domain)}, we infer that {_nice(mapped_target)} "
                    f"may exhibit an analogous relationship involving "
                    f"{' and '.join(mapped_args)} in {_nice(tgt_domain)}."
                )

        return (
            f"Since {_nice(source)} has the property '{_nice(source_property)}' "
            f"in {_nice(src_domain)}, {_nice(mapped_target)} likely has a "
            f"corresponding property in {_nice(tgt_domain)} — but the specific "
            f"form could not be determined from the current knowledge base."
        )

    def generate_analogy(self, concept_a: str, concept_b: str) -> AnalogyResult:
        """Create an analogy between any two concepts, regardless of domain.

        Resolves each concept to its domain and produces a full structural
        mapping between them.
        """
        domain_a = self._domain_of(concept_a)
        domain_b = self._domain_of(concept_b)

        if not domain_a and not domain_b:
            return AnalogyResult(
                source=concept_a,
                target=concept_b,
                explanation=(
                    f"Neither '{concept_a}' nor '{concept_b}' could be resolved "
                    f"to a known domain."
                ),
            )

        if not domain_a:
            return AnalogyResult(
                source=concept_a,
                target=concept_b,
                explanation=f"Could not resolve '{concept_a}' to a known domain.",
            )
        if not domain_b:
            return AnalogyResult(
                source=concept_a,
                target=concept_b,
                explanation=f"Could not resolve '{concept_b}' to a known domain.",
            )

        if domain_a == domain_b:
            return AnalogyResult(
                source=concept_a,
                target=concept_b,
                explanation=(
                    f"Both '{concept_a}' and '{concept_b}' belong to the same "
                    f"domain ({_nice(domain_a)}); no cross-domain analogy needed."
                ),
                confidence=1.0,
            )

        return self._build_result(domain_a, domain_b)

    def rate_analogy(self, source: str, target: str) -> float:
        """Rate the quality of an analogy between *source* and *target* on 0.0 - 1.0.

        Uses the composite structure-mapping score.  Scores above 0.6 are
        considered strong analogies.
        """
        src_domain = self._store.resolve_domain(source) or self._domain_of(source)
        tgt_domain = self._store.resolve_domain(target) or self._domain_of(target)

        if not src_domain or not tgt_domain:
            return 0.0
        if src_domain == tgt_domain:
            return 1.0

        mapping = self._get_mapping(src_domain, tgt_domain)
        return mapping.overall_score

    def ingest_domain(
        self,
        domain: str,
        concepts: List[Concept],
        relations: List[Relation],
    ) -> None:
        """Add a new domain to the store for future matching.

        This allows the engine to learn new domains at runtime.
        """
        self._store.add_domain(domain, concepts, relations)
        logger.info("Ingested domain '%s' with %d concepts, %d relations",
                     domain, len(concepts), len(relations))

    def find_analogy_semantic(
        self, concept: str, target_domain: str = ""
    ) -> Optional[AnalogyResult]:
        """Find analogies using semantic overlap of properties and relations.

        Computes Jaccard similarity over attribute keys and relation predicates
        between the source domain and every candidate domain, then blends with
        the structural-mapping score for a composite ranking.  Falls back to
        fuzzy domain-name matching when the concept cannot be resolved exactly.
        """
        source_domain = self._domain_of(concept)
        if not source_domain:
            concept_lower = concept.lower().replace(" ", "_")
            for domain in self._store.domains():
                if concept_lower in domain or domain in concept_lower:
                    source_domain = domain
                    break
        if not source_domain:
            return None

        src_concepts = self._store.get_concepts(source_domain)
        src_relations = self._store.get_relations(source_domain)

        src_attr_keys: Set[str] = set()
        for c in src_concepts:
            src_attr_keys.update(c.attributes.keys())
            src_attr_keys.update(c.attributes.values()
                                 if all(isinstance(v, str) for v in c.attributes.values())
                                 else [str(v) for v in c.attributes.values()])
        src_predicates = {r.predicate for r in src_relations}
        src_args: Set[str] = set()
        for r in src_relations:
            src_args.update(r.arguments)
        src_all = src_attr_keys | src_predicates | src_args

        best_domain: Optional[str] = None
        best_score = 0.0
        best_shared: List[str] = []
        best_src_unique: List[str] = []
        best_tgt_unique: List[str] = []

        for candidate_domain in self._store.domains():
            if candidate_domain == source_domain:
                continue
            if target_domain:
                resolved = self._store.resolve_domain(target_domain)
                if resolved and candidate_domain != resolved:
                    continue
                elif not resolved and target_domain.lower() not in candidate_domain:
                    continue

            cand_concepts = self._store.get_concepts(candidate_domain)
            cand_relations = self._store.get_relations(candidate_domain)

            cand_attr_keys: Set[str] = set()
            for c in cand_concepts:
                cand_attr_keys.update(c.attributes.keys())
                cand_attr_keys.update(c.attributes.values()
                                      if all(isinstance(v, str) for v in c.attributes.values())
                                      else [str(v) for v in c.attributes.values()])
            cand_predicates = {r.predicate for r in cand_relations}
            cand_args: Set[str] = set()
            for r in cand_relations:
                cand_args.update(r.arguments)
            cand_all = cand_attr_keys | cand_predicates | cand_args

            intersection = src_all & cand_all
            union = src_all | cand_all
            jaccard = len(intersection) / max(1, len(union))

            predicate_overlap = len(src_predicates & cand_predicates) / max(
                1, len(src_predicates | cand_predicates)
            )

            is_paired = (
                (source_domain, candidate_domain) in self._store.domain_pairs
                or (candidate_domain, source_domain) in self._store.domain_pairs
            )
            pair_bonus = 0.1 if is_paired else 0.0

            score = jaccard * 0.4 + predicate_overlap * 0.5 + pair_bonus

            if score > best_score:
                best_score = score
                best_domain = candidate_domain
                best_shared = sorted(intersection)[:5]
                best_src_unique = sorted(src_all - cand_all)[:3]
                best_tgt_unique = sorted(cand_all - src_all)[:3]

        if not best_domain or best_score < 0.15:
            return None

        mapping = self._get_mapping(source_domain, best_domain)

        explanation = (
            f"{_nice(source_domain)} is analogous to {_nice(best_domain)} "
            f"(similarity: {best_score:.0%}). "
        )
        if best_shared:
            explanation += (
                f"Shared structural elements: {', '.join(_nice(s) for s in best_shared[:3])}. "
            )
        if best_src_unique:
            explanation += (
                f"{_nice(source_domain)} uniquely has: "
                f"{', '.join(_nice(s) for s in best_src_unique[:2])}. "
            )
        if best_tgt_unique:
            explanation += (
                f"{_nice(best_domain)} uniquely has: "
                f"{', '.join(_nice(s) for s in best_tgt_unique[:2])}."
            )

        inferences = _build_inferences(mapping, self._store)

        return AnalogyResult(
            source=source_domain,
            target=best_domain,
            mapping=mapping,
            explanation=explanation,
            inferences=inferences,
            confidence=best_score,
        )

    # -- internal helpers -----------------------------------------------------

    def _domain_of(self, concept: str) -> Optional[str]:
        """Find the domain that contains *concept* (exact or fuzzy)."""
        concept_lower = concept.lower().replace(" ", "_")
        for domain, concepts in self._store.concepts.items():
            for c in concepts:
                if c.name == concept_lower or c.name == concept:
                    return domain

        for domain, relations in self._store.relations.items():
            for r in relations:
                for arg in r.arguments:
                    if arg == concept_lower or arg == concept:
                        return domain

        for domain, concepts in self._store.concepts.items():
            names = [c.name for c in concepts]
            match = _fuzzy_match(concept, names)
            if match:
                return domain

        for domain, relations in self._store.relations.items():
            all_args: List[str] = []
            for r in relations:
                all_args.extend(r.arguments)
            match = _fuzzy_match(concept, all_args)
            if match:
                return domain

        return self._store.resolve_domain(concept)

    def _get_mapping(self, source: str, target: str) -> StructureMapping:
        key = (source, target)
        if key not in self._cache:
            self._cache[key] = self._mapper.map_domains(source, target)
        return self._cache[key]

    def _build_result(self, source: str, target: str) -> AnalogyResult:
        mapping = self._get_mapping(source, target)
        explanation = _build_explanation(mapping, self._store)
        inferences = _build_inferences(mapping, self._store)
        return AnalogyResult(
            source=source,
            target=target,
            mapping=mapping,
            explanation=explanation,
            inferences=inferences,
            confidence=mapping.overall_score,
        )

    def discover_cross_domain_analogies(
        self, min_confidence: float = 0.4, max_results: int = 20,
    ) -> List[Dict[str, Any]]:
        """Scan all domain pairs and discover novel cross-domain analogies.

        This is the "aha moment" generator — finding structural parallels
        between unrelated domains (e.g., "immune system is like network
        firewall" or "neuron activation is like chemical catalysis").

        Uses community-detection-style grouping: domains with high
        structural overlap but different surface features are the most
        interesting analogies.
        """
        discoveries: List[Dict[str, Any]] = []

        all_domains = list(self._store.domains())
        if len(all_domains) < 2:
            return discoveries

        for i, d1 in enumerate(all_domains):
            concepts1 = self._store.get_concepts(d1)
            relations1 = self._store.get_relations(d1)
            if not concepts1:
                continue
            pred1 = {r.predicate for r in relations1}

            for d2 in all_domains[i + 1:]:
                concepts2 = self._store.get_concepts(d2)
                relations2 = self._store.get_relations(d2)
                if not concepts2:
                    continue
                pred2 = {r.predicate for r in relations2}

                shared_preds = pred1 & pred2
                all_preds = pred1 | pred2
                if not all_preds:
                    continue
                structural_sim = len(shared_preds) / len(all_preds)

                attr_keys1 = set()
                for c in concepts1:
                    attr_keys1.update(c.attributes.keys())
                attr_keys2 = set()
                for c in concepts2:
                    attr_keys2.update(c.attributes.keys())
                surface_sim = (len(attr_keys1 & attr_keys2)
                               / max(1, len(attr_keys1 | attr_keys2)))

                novelty = structural_sim * (1.0 - surface_sim * 0.5)
                if novelty < min_confidence:
                    continue

                concept_map: List[Tuple[str, str]] = []
                for c1 in concepts1[:5]:
                    best_match = ""
                    best_score = 0.0
                    for c2 in concepts2[:5]:
                        overlap = (set(c1.attributes.keys())
                                   & set(c2.attributes.keys()))
                        s = len(overlap) / max(1, len(set(c1.attributes.keys())
                                                       | set(c2.attributes.keys())))
                        if s > best_score:
                            best_score = s
                            best_match = c2.name
                    if best_match:
                        concept_map.append((c1.name, best_match))

                inferences: List[str] = []
                for pred in shared_preds:
                    src_args = set()
                    tgt_args = set()
                    for r in relations1:
                        if r.predicate == pred:
                            src_args.update(r.arguments)
                    for r in relations2:
                        if r.predicate == pred:
                            tgt_args.update(r.arguments)
                    if src_args and tgt_args:
                        s_example = next(iter(src_args))
                        t_example = next(iter(tgt_args))
                        inferences.append(
                            f"'{pred}' in {d1} ({s_example}) may parallel "
                            f"'{pred}' in {d2} ({t_example})")

                discoveries.append({
                    "source_domain": d1,
                    "target_domain": d2,
                    "structural_similarity": round(structural_sim, 3),
                    "surface_similarity": round(surface_sim, 3),
                    "novelty_score": round(novelty, 3),
                    "shared_relations": sorted(shared_preds),
                    "concept_mapping": concept_map[:5],
                    "inferences": inferences[:5],
                })

        discoveries.sort(key=lambda x: x["novelty_score"], reverse=True)
        return discoveries[:max_results]
