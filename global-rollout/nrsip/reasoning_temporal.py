"""NRS Reasoning — Temporal & Quantitative Cognition.

Time-aware facts, temporal ordering, number extraction, unit
normalization, comparison, and arithmetic over extracted values.

Gives the system a sense of "when" and "how much" — abilities
the symbolic graph alone lacks.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphNode, RelationType


# ══════════════════════════════════════════════════════════════════════════════
#  TEMPORAL REASONING
# ══════════════════════════════════════════════════════════════════════════════

class TemporalRelation(str, Enum):
    BEFORE = "before"
    AFTER = "after"
    DURING = "during"
    OVERLAPS = "overlaps"
    STARTS = "starts"
    ENDS = "ends"
    EQUALS = "equals"
    UNKNOWN = "unknown"


@dataclass
class TemporalFact:
    concept: str
    year_start: Optional[int] = None
    year_end: Optional[int] = None
    is_ongoing: bool = False
    era: str = ""
    raw_text: str = ""
    confidence: float = 0.5

    @property
    def has_time(self) -> bool:
        return self.year_start is not None

    @property
    def duration(self) -> Optional[int]:
        if self.year_start and self.year_end:
            return self.year_end - self.year_start
        return None

    def is_current(self, reference_year: int = 2026) -> bool:
        if self.is_ongoing:
            return True
        if self.year_end and self.year_end >= reference_year:
            return True
        if self.year_start and not self.year_end:
            return True
        return False


_YEAR_PATTERN = re.compile(r"\b(\d{4})\b")
_CENTURY_PATTERN = re.compile(r"(\d{1,2})(?:st|nd|rd|th)\s+century", re.IGNORECASE)
_DECADE_PATTERN = re.compile(r"(\d{4})s")
_ERA_KEYWORDS = {
    "ancient": (-3000, 500),
    "medieval": (500, 1500),
    "renaissance": (1400, 1600),
    "modern": (1800, 2026),
    "contemporary": (1950, 2026),
}
_ONGOING_SIGNALS = {"currently", "today", "now", "present", "ongoing", "still", "continues"}


class TemporalExtractor:
    """Extract temporal information from text."""

    def extract(self, text: str, concept: str = "") -> TemporalFact:
        tl = text.lower()
        years = [int(y) for y in _YEAR_PATTERN.findall(text) if 100 <= int(y) <= 2100]

        year_start = min(years) if years else None
        year_end = max(years) if len(years) > 1 else None

        m = _CENTURY_PATTERN.search(text)
        if m and not year_start:
            century = int(m.group(1))
            year_start = (century - 1) * 100
            year_end = century * 100

        m = _DECADE_PATTERN.search(text)
        if m and not year_start:
            year_start = int(m.group(1))
            year_end = year_start + 9

        is_ongoing = any(w in tl for w in _ONGOING_SIGNALS)

        era = ""
        for era_name, (era_start, era_end) in _ERA_KEYWORDS.items():
            if era_name in tl:
                era = era_name
                if not year_start:
                    year_start = era_start
                    year_end = era_end
                break

        return TemporalFact(
            concept=concept, year_start=year_start, year_end=year_end,
            is_ongoing=is_ongoing, era=era, raw_text=text[:200],
        )


class TemporalReasoner:
    """Reason about temporal relations between facts."""

    def __init__(self) -> None:
        self._facts: Dict[str, TemporalFact] = {}
        self._extractor = TemporalExtractor()

    def add_fact(self, concept: str, text: str) -> TemporalFact:
        tf = self._extractor.extract(text, concept)
        self._facts[concept.lower()] = tf
        return tf

    def get_fact(self, concept: str) -> Optional[TemporalFact]:
        return self._facts.get(concept.lower())

    def relate(self, concept_a: str, concept_b: str) -> TemporalRelation:
        a = self._facts.get(concept_a.lower())
        b = self._facts.get(concept_b.lower())
        if not a or not b or not a.has_time or not b.has_time:
            return TemporalRelation.UNKNOWN

        a_start = a.year_start or 0
        a_end = a.year_end or a_start
        b_start = b.year_start or 0
        b_end = b.year_end or b_start

        if a_end < b_start:
            return TemporalRelation.BEFORE
        if a_start > b_end:
            return TemporalRelation.AFTER
        if a_start == b_start and a_end == b_end:
            return TemporalRelation.EQUALS
        if a_start <= b_start and a_end >= b_end:
            return TemporalRelation.DURING
        return TemporalRelation.OVERLAPS

    def is_current(self, concept: str) -> Optional[bool]:
        fact = self._facts.get(concept.lower())
        if not fact:
            return None
        return fact.is_current()

    def timeline(self, concepts: Optional[List[str]] = None) -> List[Tuple[str, Optional[int]]]:
        if concepts:
            items = [(c, self._facts.get(c.lower())) for c in concepts]
        else:
            items = list(self._facts.items())

        timed = [(name, f.year_start) for name, f in items if f and f.has_time]
        timed.sort(key=lambda x: x[1] or 0)
        return timed


# ══════════════════════════════════════════════════════════════════════════════
#  QUANTITATIVE REASONING
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class QuantityFact:
    concept: str
    value: float
    unit: str
    raw_text: str = ""
    confidence: float = 0.5

    def __str__(self) -> str:
        if self.value == int(self.value):
            return f"{int(self.value)} {self.unit}"
        return f"{self.value:.2f} {self.unit}"


_NUMBER_PATTERN = re.compile(
    r"(?:approximately|about|roughly|nearly|over|under|around|exactly)?\s*"
    r"(\d[\d,]*\.?\d*)\s*"
    r"(billion|million|thousand|trillion|hundred|percent|%|"
    r"km|mi|m|cm|mm|ft|in|kg|g|lb|oz|"
    r"°[CF]|degrees?|"
    r"years?|months?|days?|hours?|minutes?|seconds?|"
    r"people|inhabitants|dollars?|euros?|"
    r"watts?|joules?|calories?|"
    r"liters?|litres?|gallons?|"
    r"mph|km/h|m/s)?",
    re.IGNORECASE,
)

_MULTIPLIERS = {
    "trillion": 1e12, "billion": 1e9, "million": 1e6,
    "thousand": 1e3, "hundred": 1e2,
}

_UNIT_NORMALIZE: Dict[str, str] = {
    "%": "percent", "°c": "celsius", "°f": "fahrenheit",
    "km": "kilometers", "mi": "miles", "m": "meters",
    "cm": "centimeters", "mm": "millimeters",
    "ft": "feet", "in": "inches",
    "kg": "kilograms", "g": "grams", "lb": "pounds", "oz": "ounces",
    "km/h": "km/h", "mph": "mph", "m/s": "m/s",
}

_UNIT_CONVERSIONS: Dict[Tuple[str, str], float] = {
    ("miles", "kilometers"): 1.60934,
    ("kilometers", "miles"): 0.62137,
    ("pounds", "kilograms"): 0.45359,
    ("kilograms", "pounds"): 2.20462,
    ("fahrenheit", "celsius"): None,
    ("feet", "meters"): 0.3048,
    ("meters", "feet"): 3.28084,
    ("inches", "centimeters"): 2.54,
    ("centimeters", "inches"): 0.39370,
    ("gallons", "liters"): 3.78541,
    ("liters", "gallons"): 0.26417,
}


class QuantityExtractor:
    """Extract numerical quantities from text."""

    def extract_all(self, text: str, concept: str = "") -> List[QuantityFact]:
        results: List[QuantityFact] = []
        for m in _NUMBER_PATTERN.finditer(text):
            num_str = m.group(1).replace(",", "")
            unit_str = (m.group(2) or "").lower().strip()

            try:
                value = float(num_str)
            except ValueError:
                continue

            if unit_str in _MULTIPLIERS:
                value *= _MULTIPLIERS[unit_str]
                unit_str = ""

            unit = _UNIT_NORMALIZE.get(unit_str, unit_str)
            if not unit:
                unit = "units"

            results.append(QuantityFact(
                concept=concept, value=value, unit=unit,
                raw_text=text[:200],
            ))

        return results

    def extract_primary(self, text: str, concept: str = "") -> Optional[QuantityFact]:
        all_q = self.extract_all(text, concept)
        return all_q[0] if all_q else None


class QuantitativeReasoner:
    """Compare, rank, and do arithmetic over extracted quantities."""

    def __init__(self) -> None:
        self._facts: Dict[str, List[QuantityFact]] = defaultdict(list)
        self._extractor = QuantityExtractor()

    def add_fact(self, concept: str, text: str) -> List[QuantityFact]:
        quantities = self._extractor.extract_all(text, concept)
        self._facts[concept.lower()].extend(quantities)
        return quantities

    def get_quantities(self, concept: str) -> List[QuantityFact]:
        return self._facts.get(concept.lower(), [])

    def compare(self, concept_a: str, concept_b: str,
                unit: str = "") -> Optional[str]:
        qa = self._facts.get(concept_a.lower(), [])
        qb = self._facts.get(concept_b.lower(), [])
        if not qa or not qb:
            return None

        a = qa[0]
        b = qb[0]

        if a.unit != b.unit and unit:
            a_conv = self._convert(a, unit)
            b_conv = self._convert(b, unit)
            if a_conv and b_conv:
                a, b = a_conv, b_conv

        if a.unit != b.unit:
            return f"Cannot compare: {a.unit} vs {b.unit}"

        if a.value > b.value:
            ratio = a.value / b.value if b.value != 0 else float("inf")
            return (f"{concept_a} ({a}) is greater than {concept_b} ({b}) "
                    f"by a factor of {ratio:.1f}")
        elif b.value > a.value:
            ratio = b.value / a.value if a.value != 0 else float("inf")
            return (f"{concept_b} ({b}) is greater than {concept_a} ({a}) "
                    f"by a factor of {ratio:.1f}")
        return f"{concept_a} and {concept_b} are equal ({a})"

    def rank(self, concepts: List[str], unit: str = "") -> List[Tuple[str, QuantityFact]]:
        items: List[Tuple[str, QuantityFact]] = []
        for c in concepts:
            qs = self._facts.get(c.lower(), [])
            if qs:
                items.append((c, qs[0]))

        items.sort(key=lambda x: x[1].value, reverse=True)
        return items

    def sum_quantities(self, concepts: List[str]) -> Optional[QuantityFact]:
        total = 0.0
        unit = ""
        for c in concepts:
            qs = self._facts.get(c.lower(), [])
            if qs:
                if not unit:
                    unit = qs[0].unit
                if qs[0].unit == unit:
                    total += qs[0].value

        if unit:
            return QuantityFact(concept="sum", value=total, unit=unit)
        return None

    def _convert(self, fact: QuantityFact, target_unit: str) -> Optional[QuantityFact]:
        key = (fact.unit, target_unit)
        factor = _UNIT_CONVERSIONS.get(key)
        if factor is None:
            return None
        return QuantityFact(
            concept=fact.concept,
            value=fact.value * factor,
            unit=target_unit,
        )
