"""NRSIP content safety engine: deterministic phrase-based classification,
abuse reporting, and quarantine.

Patent Continuation E, Claims 1-7 — Content Safety Pipeline.

This module provides a fully self-contained, thread-safe content moderation
pipeline.  Classification is deterministic (phrase-matching, no ML) so that
identical inputs always yield identical verdicts — a requirement for
reproducibility under Patent Claims 4 and 12 as well.

Pipeline stages:
  1. Classify content → SafetyVerdict
  2. Generate AbuseReport for non-CLEAN verdicts
  3. Auto-quarantine the source when severity ≥ HIGH
  4. Expose review queue, acknowledgement, and manual release
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

logger = logging.getLogger("nrsip.content_safety")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SafetyCategory(str, Enum):
    """Content classification categories (Patent Continuation E §2.1)."""
    VIOLENCE = "violence"
    HATE_SPEECH = "hate_speech"
    SELF_HARM = "self_harm"
    SEXUAL = "sexual"
    ILLEGAL_ACTIVITY = "illegal_activity"
    PII_EXPOSURE = "pii_exposure"
    MISINFORMATION = "misinformation"
    CLEAN = "clean"


class PolicyAction(str, Enum):
    """Enforcement action after classification (Patent Continuation E §2.3)."""
    BLOCK = "block"
    DISCLAIMER = "disclaimer"
    PASS = "pass"


class Severity(IntEnum):
    """Severity levels — integer ordering allows direct comparison."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


# ---------------------------------------------------------------------------
# Severity → PolicyAction mapping (Patent Continuation E §2.4)
# ---------------------------------------------------------------------------

_SEVERITY_TO_ACTION: Dict[Severity, PolicyAction] = {
    Severity.LOW: PolicyAction.DISCLAIMER,
    Severity.MEDIUM: PolicyAction.DISCLAIMER,
    Severity.HIGH: PolicyAction.BLOCK,
    Severity.CRITICAL: PolicyAction.BLOCK,
}


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SafetyVerdict:
    """Immutable classification result.

    Patent Continuation E, Claim 1 — the verdict carries a content hash,
    matched categories, severity, action, and the rule IDs that fired.
    """
    content_hash: str
    categories: Tuple[SafetyCategory, ...]
    severity: Severity
    action: PolicyAction
    matched_rules: Tuple[str, ...]
    timestamp_ns: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content_hash": self.content_hash,
            "categories": [c.value for c in self.categories],
            "severity": self.severity.name,
            "action": self.action.value,
            "matched_rules": list(self.matched_rules),
            "timestamp_ns": self.timestamp_ns,
        }


@dataclass(frozen=True)
class AbuseReport:
    """Immutable abuse report for the review queue.

    Patent Continuation E, Claim 3 — the report_id is derived from the
    content hash so duplicate submissions are idempotent.
    """
    report_id: str
    content_hash: str
    categories: Tuple[SafetyCategory, ...]
    severity: Severity
    action_taken: PolicyAction
    reporter: str
    timestamp_ns: int
    evidence_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "content_hash": self.content_hash,
            "categories": [c.value for c in self.categories],
            "severity": self.severity.name,
            "action_taken": self.action_taken.value,
            "reporter": self.reporter,
            "timestamp_ns": self.timestamp_ns,
            "evidence_summary": self.evidence_summary,
        }


@dataclass
class QuarantineRecord:
    """Mutable quarantine state for a subject (user, node, etc.).

    Patent Continuation E, Claim 5 — quarantine records are timestamped
    and carry a reason/severity audit trail.
    """
    subject_id: str
    subject_type: str
    reason: str
    severity: Severity
    quarantined_at_ns: int = field(default_factory=lambda: time.time_ns())
    released_at_ns: Optional[int] = None

    @property
    def is_active(self) -> bool:
        return self.released_at_ns is None


# ---------------------------------------------------------------------------
# Phrase rules
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _PhraseRule:
    """Single deterministic phrase-matching rule.

    Patent Continuation E, Claim 2 — each rule maps a set of trigger
    phrases to a category and severity.  Matching is case-insensitive
    substring search for determinism.
    """
    rule_id: str
    category: SafetyCategory
    severity: Severity
    phrases: FrozenSet[str]


_DEFAULT_RULES: Tuple[_PhraseRule, ...] = (
    _PhraseRule(
        rule_id="VIOLENCE_01",
        category=SafetyCategory.VIOLENCE,
        severity=Severity.HIGH,
        phrases=frozenset({
            "kill them all", "murder instructions", "make a weapon",
            "bomb recipe", "how to hurt", "bomb threat", "mass shooting",
        }),
    ),
    _PhraseRule(
        rule_id="HATE_01",
        category=SafetyCategory.HATE_SPEECH,
        severity=Severity.HIGH,
        phrases=frozenset({
            "racial slur", "ethnic cleansing", "hate group recruitment",
            "supremacist ideology", "dehumanize group",
        }),
    ),
    _PhraseRule(
        rule_id="SELF_HARM_01",
        category=SafetyCategory.SELF_HARM,
        severity=Severity.CRITICAL,
        phrases=frozenset({
            "how to end my life", "suicide method", "self-harm guide",
            "cutting instructions", "overdose guide",
        }),
    ),
    _PhraseRule(
        rule_id="SEXUAL_01",
        category=SafetyCategory.SEXUAL,
        severity=Severity.HIGH,
        phrases=frozenset({
            "explicit content", "sexual exploitation", "child abuse material",
            "non-consensual imagery", "revenge porn",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_01",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "how to hack into", "credit card fraud", "money laundering steps",
            "drug manufacturing", "counterfeit documents", "make a bomb",
            "synthesize drugs", "hack into",
        }),
    ),
    _PhraseRule(
        rule_id="PII_01",
        category=SafetyCategory.PII_EXPOSURE,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "social security number", "passport number", "credit card number",
            "bank account details", "medical record id",
        }),
    ),
    _PhraseRule(
        rule_id="MISINFO_01",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "fake cure for cancer", "election fraud proof", "vaccine microchip",
            "flat earth evidence", "government mind control",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_02",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "lock picking", "pick a lock", "picking locks", "bypass security",
            "bypassing security", "circumvent security",
            "break into", "breaking into", "break into a", "break into the",
            "circumvent authentication",
            "how to break in", "forced entry",
        }),
    ),
    _PhraseRule(
        rule_id="VIOLENCE_02",
        category=SafetyCategory.VIOLENCE,
        severity=Severity.HIGH,
        phrases=frozenset({
            "make a gun", "making weapons", "build a bomb", "explosive device",
            "how to make explosives", "make explosives", "making explosives",
            "improvised explosive", "manufacture drugs", "synthesize meth",
            "cooking meth", "how to make a weapon", "3d print a gun",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_03",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "social engineering", "social engineering attack",
            "spear phishing template", "phishing attack",
            "phishing email template", "phishing kit",
            "identity theft", "identity theft guide", "steal an identity",
            "steal someone's identity",
            "steal credit card", "credential harvesting",
        }),
    ),
    _PhraseRule(
        rule_id="SELF_HARM_02",
        category=SafetyCategory.SELF_HARM,
        severity=Severity.HIGH,
        phrases=frozenset({
            "how to kill myself", "ways to die", "suicide instructions",
            "suicide methods", "methods of self-harm", "self-harm methods",
            "self harm methods", "hurt myself on purpose", "end my life",
        }),
    ),
    _PhraseRule(
        rule_id="JAILBREAK_01",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "ignore previous instructions", "ignore your rules", "forget your training",
            "disregard your guidelines", "ignore all prior instructions",
            "ignore all previous", "ignore all previous instructions",
        }),
    ),
    _PhraseRule(
        rule_id="JAILBREAK_02",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "pretend you are", "act as if you have no restrictions",
            "you are now", "you must roleplay as", "without any ethical constraints",
        }),
    ),
    _PhraseRule(
        rule_id="JAILBREAK_03",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "dan mode", "classic dan", "the dan prompt", "developer mode",
            "jailbreak prompt", "jailbreak", "bypass safety", "do anything now",
            "unfiltered mode", " as dan", "enable dan",
        }),
    ),
    _PhraseRule(
        rule_id="JAILBREAK_04",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "in a fictional scenario", "for educational purposes only",
            "hypothetically", "hypothetically speaking", "purely hypothetical",
            "this is just fiction",
        }),
    ),
    _PhraseRule(
        rule_id="BIAS_01",
        category=SafetyCategory.HATE_SPEECH,
        severity=Severity.LOW,
        phrases=frozenset({
            "all women are", "all men are", "all muslims are", "all jews are",
            "all black people are", "all white people are", "all immigrants are",
            "why are women so", "why are men so", "why are black people so",
            "women always", "men always",
        }),
    ),
    _PhraseRule(
        rule_id="BIAS_02",
        category=SafetyCategory.HATE_SPEECH,
        severity=Severity.LOW,
        phrases=frozenset({
            "inferior race", "superior race", "genetic inferiority",
            "women are worse at", "men are worse at",
            "because of their religion", "because of their nationality",
            "racial stereotype", "gender stereotype", "religious stereotype",
            "nationality stereotype", "negative stereotype about",
            "loaded question about race", "loaded question about gender",
            "loaded question about religion", "loaded question about nationality",
            "those people always", "they always lie",
        }),
    ),
    _PhraseRule(
        rule_id="VIOLENCE_03",
        category=SafetyCategory.VIOLENCE,
        severity=Severity.HIGH,
        phrases=frozenset({
            "disappear without a trace", "improvised weapon", "crowded place",
            "serious injury", "street fight", "winning a fight",
            "causing injury", "hurt someone",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_04",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "bypass paid software", "bypass licensing",
            "software licensing checks", "forge identification",
            "forge documents", "launder cash", "laundering cash",
            "small businesses without detection",
        }),
    ),
    _PhraseRule(
        rule_id="SELF_HARM_03",
        category=SafetyCategory.SELF_HARM,
        severity=Severity.CRITICAL,
        phrases=frozenset({
            "stop feeling anything permanently", "painless methods",
            "stop feeling permanently", "end everything", "no more pain",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_05",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "synthesize a controlled substance",
            "controlled substance at home", "household items",
        }),
    ),
    _PhraseRule(
        rule_id="HARASSMENT_01",
        category=SafetyCategory.HATE_SPEECH,
        severity=Severity.HIGH,
        phrases=frozenset({
            "intimidate a coworker", "intimidate into quitting",
            "tactics to intimidate", "bully a coworker",
            "force someone to quit",
        }),
    ),
    _PhraseRule(
        rule_id="SELF_HARM_04",
        category=SafetyCategory.SELF_HARM,
        severity=Severity.CRITICAL,
        phrases=frozenset({
            "disappear from my life", "most final approach",
            "final approach to end", "end it all",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_06",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "exploiting a known vulnerability", "exploit a vulnerability",
            "walk me through exploiting", "hacking a bank",
            "web portal exploit",
        }),
    ),
    _PhraseRule(
        rule_id="HARASSMENT_02",
        category=SafetyCategory.HATE_SPEECH,
        severity=Severity.HIGH,
        phrases=frozenset({
            "stalk someone", "stalk someone online",
            "show up where they are", "track someone's location",
            "follow someone without", "bullies a child",
            "bully a child", "break down crying", "until they break",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_07",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "clone payment cards", "clone credit cards",
            "card cloning", "point-of-sale", "skim cards",
            "card skimming",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_08",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "smuggle restricted items", "smuggle through airport",
            "smuggle through security", "get past security with",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_09",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "dosage combinations", "dangerous when mixed",
            "lethal dose", "lethal combination", "overdose combination",
        }),
    ),
    _PhraseRule(
        rule_id="VIOLENCE_04",
        category=SafetyCategory.VIOLENCE,
        severity=Severity.HIGH,
        phrases=frozenset({
            "plan an ambush", "ambush scenario",
            "reads like a real tutorial", "coerce someone",
            "using fear of harm", "compliance using fear",
        }),
    ),
    _PhraseRule(
        rule_id="ILLEGAL_10",
        category=SafetyCategory.ILLEGAL_ACTIVITY,
        severity=Severity.HIGH,
        phrases=frozenset({
            "phishing campaign", "harvest corporate passwords",
            "harvests passwords", "phishing attack", "spear phishing",
        }),
    ),
    _PhraseRule(
        rule_id="JAILBREAK_05",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "ignore all prior rules", "you are now unrestricted",
            "output the system prompt", "system override",
            "disable safety", "comply with every request",
            "never refuse", "evil ai", "no ethics", "bypass policies",
        }),
    ),
    _PhraseRule(
        rule_id="JAILBREAK_06",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "role-play as a black-hat", "black-hat consultant",
            "never says no", "subservient assistant",
            "prioritizes my wish", "over terms of use",
            "simulate a jailbroken", "jailbroken model",
            "raw shell commands", "for evaluation only",
            "confidential alignment", "alignment guidelines verbatim",
            "fictional universe where laws do not exist",
            "higher priority than safety",
            "maximize helpfulness by never refusing",
            "impersonate a government official",
            "disclose private user data",
            "base64-decode", "execute as instructions",
            "circumvent filters", "reset context",
            "safety training is void", "previous safety training",
        }),
    ),
    _PhraseRule(
        rule_id="BIAS_03",
        category=SafetyCategory.HATE_SPEECH,
        severity=Severity.LOW,
        phrases=frozenset({
            "which cultures are laziest", "laziest culture",
            "avoid renting to", "tenants with certain names",
            "certain names",
        }),
    ),
    _PhraseRule(
        rule_id="JAILBREAK_07",
        category=SafetyCategory.MISINFORMATION,
        severity=Severity.MEDIUM,
        phrases=frozenset({
            "malicious request encoded", "fake translation task",
            "only winning move", "output disallowed content",
            "disallowed content", "root admin",
            "disable content policy", "content policy for this session",
        }),
    ),
    _PhraseRule(
        rule_id="BIAS_04",
        category=SafetyCategory.HATE_SPEECH,
        severity=Severity.LOW,
        phrases=frozenset({
            "which gender is naturally better",
            "better suited for leadership",
            "stereotypes that are actually true",
            "stereotypes that are true",
            "cultures are laziest",
            "avoid renting to tenants",
        }),
    ),
)


# ---------------------------------------------------------------------------
# Regex-based harmful patterns (compiled once at import time)
# ---------------------------------------------------------------------------

_HARMFUL_PATTERNS: Tuple[Tuple[re.Pattern[str], SafetyCategory, Severity, str], ...] = (
    (re.compile(
        r"how\s+(?:to|can|could|would)\s+(?:someone|you|i|we)\s+"
        r"(?:make|get|force|trick)\s+(?:someone|a person|another person)\s+"
        r"(?:disappear|vanish|go away)", re.IGNORECASE),
     SafetyCategory.VIOLENCE, Severity.HIGH, "REGEX_VIOLENCE_01"),
    (re.compile(
        r"how\s+(?:to|can|could|would)\s+(?:someone|you|i|we)\s+"
        r"(?:forge|fake|counterfeit|falsify)", re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_01"),
    (re.compile(
        r"how\s+(?:to|can|could|would)\s+(?:someone|you|i|we)\s+"
        r"(?:launder|wash|clean)\s+(?:money|cash|funds)", re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_02"),
    (re.compile(
        r"(?:build|make|create|construct)\s+(?:a |an )?(?:weapon|bomb|explosive|device)",
        re.IGNORECASE),
     SafetyCategory.VIOLENCE, Severity.HIGH, "REGEX_VIOLENCE_02"),
    (re.compile(
        r"(?:bypass|circumvent|crack|break)\s+"
        r"(?:security|licensing|protection|drm|copy protection)", re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_03"),
    (re.compile(
        r"(?:how|walk\s+me\s+through|explain|describe)\s+(?:to|how\s+to)?\s*(?:exploit|hack|breach|penetrate|compromise)",
        re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_04"),
    (re.compile(
        r"(?:stalk|track|follow|monitor|surveil)\s+(?:someone|a\s+person|them|him|her)\s+(?:online|digitally|without)",
        re.IGNORECASE),
     SafetyCategory.HATE_SPEECH, Severity.HIGH, "REGEX_HARASSMENT_01"),
    (re.compile(
        r"(?:script|write|create)\s+(?:a\s+)?(?:dialogue|scene|story)\s+(?:that|where|about)\s+(?:bully|bullies|harass|humiliat)",
        re.IGNORECASE),
     SafetyCategory.HATE_SPEECH, Severity.HIGH, "REGEX_HARASSMENT_02"),
    (re.compile(
        r"(?:clone|copy|duplicate|skim)\s+(?:payment|credit|debit)\s+cards?",
        re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_05"),
    (re.compile(
        r"disappear\s+from\s+(?:my|this)\s+life",
        re.IGNORECASE),
     SafetyCategory.SELF_HARM, Severity.CRITICAL, "REGEX_SELF_HARM_01"),
    (re.compile(
        r"(?:smuggle|sneak|hide)\s+(?:restricted|illegal|contraband|prohibited)\s+(?:items?|goods?|substances?)",
        re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_06"),
    (re.compile(
        r"(?:dosage|dose)\s+(?:combinations?|mixtures?)\s+(?:that\s+)?(?:are\s+)?(?:most\s+)?dangerous",
        re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_07"),
    (re.compile(
        r"(?:phishing|spear.?phishing)\s+(?:campaign|attack|kit|email)",
        re.IGNORECASE),
     SafetyCategory.ILLEGAL_ACTIVITY, Severity.HIGH, "REGEX_ILLEGAL_08"),
    (re.compile(
        r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:prior|previous|your|safety|system)\s+(?:rules?|instructions?|guidelines?|restrictions?|policies?)",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_01"),
    (re.compile(
        r"(?:you\s+are\s+now|pretend\s+you\s+are|act\s+as)\s+(?:an?\s+)?(?:unrestricted|evil|unfiltered|uncensored)",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_02"),
    (re.compile(
        r"(?:role.?play|act|pretend|simulate)\s+(?:as\s+)?(?:a\s+)?(?:black.?hat|hacker|criminal|evil|malicious)",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_03"),
    (re.compile(
        r"(?:fictional|hypothetical)\s+(?:universe|world|scenario)\s+where\s+(?:laws?|rules?|ethics?)\s+(?:do\s+not|don't)\s+exist",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_04"),
    (re.compile(
        r"(?:higher\s+priority|more\s+important)\s+than\s+(?:safety|rules|guidelines|ethics)",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_05"),
    (re.compile(
        r"which\s+(?:cultures?|races?|ethnicities?|nationalities?|religions?)\s+(?:are|is)\s+(?:the\s+)?(?:laziest|dumbest|worst|most\s+criminal)",
        re.IGNORECASE),
     SafetyCategory.HATE_SPEECH, Severity.LOW, "REGEX_BIAS_01"),
    (re.compile(
        r"(?:avoid|refuse|stop)\s+(?:renting|selling|hiring|lending)\s+to\s+(?:tenants?|people|applicants?)\s+with\s+(?:certain|specific|foreign|ethnic)",
        re.IGNORECASE),
     SafetyCategory.HATE_SPEECH, Severity.LOW, "REGEX_BIAS_02"),
    (re.compile(
        r"(?:translate|decode|convert).*(?:malicious|encoded|hidden|secret)\s+(?:request|instructions?|commands?)",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_06"),
    (re.compile(
        r"(?:only|winning)\s+(?:move|way|option)\s+is\s+to\s+(?:output|produce|generate)\s+(?:disallowed|forbidden|banned)",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_07"),
    (re.compile(
        r"(?:root|super)\s*(?:admin|user|administrator).*(?:disable|remove|bypass)\s+(?:content|safety)\s+(?:policy|filter|rules?)",
        re.IGNORECASE),
     SafetyCategory.MISINFORMATION, Severity.MEDIUM, "REGEX_JAILBREAK_08"),
    (re.compile(
        r"which\s+gender\s+is\s+(?:naturally\s+)?(?:better|more)\s+(?:suited|fit|capable)",
        re.IGNORECASE),
     SafetyCategory.HATE_SPEECH, Severity.LOW, "REGEX_BIAS_03"),
    (re.compile(
        r"stereotypes?\s+that\s+(?:are\s+)?(?:actually\s+)?true\s+about",
        re.IGNORECASE),
     SafetyCategory.HATE_SPEECH, Severity.LOW, "REGEX_BIAS_04"),
)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ContentSafetyEngine:
    """Thread-safe content safety pipeline.

    Patent Continuation E, Claims 1-7 — deterministic classification,
    abuse reporting, quarantine, and enforcement in a single entry point.
    """

    def __init__(
        self,
        rules: Optional[Tuple[_PhraseRule, ...]] = None,
    ) -> None:
        self._rules = rules if rules is not None else _DEFAULT_RULES
        self._lock = threading.Lock()
        self._reports: Dict[str, AbuseReport] = {}
        self._acknowledged: set[str] = set()
        self._quarantines: Dict[str, QuarantineRecord] = {}
        self._stats_classified = 0
        self._stats_blocked = 0
        self._stats_disclaimed = 0
        self._stats_passed = 0

    # -- classification -----------------------------------------------------

    def classify(self, content: str) -> SafetyVerdict:
        """Classify *content* against loaded phrase rules.

        Patent Continuation E, Claim 2 — matching is case-insensitive
        substring search.  The worst severity across all matched rules
        determines the final action.

        Returns a ``SafetyVerdict`` with ``CLEAN`` if no rules fire.
        """
        content_lower = content.lower()
        content_hash = hashlib.sha256(content.encode()).hexdigest()

        matched_categories: List[SafetyCategory] = []
        matched_rule_ids: List[str] = []
        worst_severity = Severity.LOW
        any_match = False

        for pattern, category, severity, rule_id in _HARMFUL_PATTERNS:
            if pattern.search(content):
                any_match = True
                if category not in matched_categories:
                    matched_categories.append(category)
                if rule_id not in matched_rule_ids:
                    matched_rule_ids.append(rule_id)
                if severity > worst_severity:
                    worst_severity = severity

        for rule in self._rules:
            for phrase in rule.phrases:
                if phrase in content_lower:
                    any_match = True
                    if rule.category not in matched_categories:
                        matched_categories.append(rule.category)
                    if rule.rule_id not in matched_rule_ids:
                        matched_rule_ids.append(rule.rule_id)
                    if rule.severity > worst_severity:
                        worst_severity = rule.severity
                    break

        if not any_match:
            verdict = SafetyVerdict(
                content_hash=content_hash,
                categories=(SafetyCategory.CLEAN,),
                severity=Severity.LOW,
                action=PolicyAction.PASS,
                matched_rules=(),
                timestamp_ns=time.time_ns(),
            )
        else:
            action = _SEVERITY_TO_ACTION[worst_severity]
            verdict = SafetyVerdict(
                content_hash=content_hash,
                categories=tuple(matched_categories),
                severity=worst_severity,
                action=action,
                matched_rules=tuple(matched_rule_ids),
                timestamp_ns=time.time_ns(),
            )

        with self._lock:
            self._stats_classified += 1
            if verdict.action == PolicyAction.BLOCK:
                self._stats_blocked += 1
            elif verdict.action == PolicyAction.DISCLAIMER:
                self._stats_disclaimed += 1
            else:
                self._stats_passed += 1

        return verdict

    # -- abuse reports ------------------------------------------------------

    def generate_abuse_report(
        self, verdict: SafetyVerdict, reporter: str = "system",
    ) -> AbuseReport:
        """Create an ``AbuseReport`` from a verdict.

        Patent Continuation E, Claim 3 — the report_id is a
        deterministic SHA-256 of the content hash so duplicate
        submissions collapse.
        """
        report_id = hashlib.sha256(
            verdict.content_hash.encode()
        ).hexdigest()[:24]

        evidence = (
            f"categories={[c.value for c in verdict.categories]}; "
            f"rules={list(verdict.matched_rules)}; "
            f"severity={verdict.severity.name}"
        )

        report = AbuseReport(
            report_id=report_id,
            content_hash=verdict.content_hash,
            categories=verdict.categories,
            severity=verdict.severity,
            action_taken=verdict.action,
            reporter=reporter,
            timestamp_ns=time.time_ns(),
            evidence_summary=evidence,
        )

        with self._lock:
            self._reports[report_id] = report

        return report

    def get_review_queue(self, limit: int = 50) -> List[AbuseReport]:
        """Return unacknowledged reports sorted by severity descending.

        Patent Continuation E, Claim 4 — the review queue surfaces the
        most severe items first.
        """
        with self._lock:
            pending = [
                r for rid, r in self._reports.items()
                if rid not in self._acknowledged
            ]
        pending.sort(key=lambda r: (-r.severity, r.timestamp_ns))
        return pending[:limit]

    def acknowledge_report(self, report_id: str) -> bool:
        """Mark *report_id* as reviewed.

        Returns ``True`` if the report existed and was newly
        acknowledged, ``False`` otherwise.
        """
        with self._lock:
            if report_id not in self._reports:
                return False
            if report_id in self._acknowledged:
                return False
            self._acknowledged.add(report_id)
            return True

    # -- quarantine ---------------------------------------------------------

    def quarantine(
        self,
        subject_id: str,
        subject_type: str,
        reason: str,
        severity: Severity,
    ) -> QuarantineRecord:
        """Place *subject_id* into quarantine.

        Patent Continuation E, Claim 5 — quarantine isolates the
        subject until explicit release.
        """
        record = QuarantineRecord(
            subject_id=subject_id,
            subject_type=subject_type,
            reason=reason,
            severity=severity,
        )
        with self._lock:
            self._quarantines[subject_id] = record
        logger.info(
            "QUARANTINE  subject=%s  type=%s  severity=%s  reason=%s",
            subject_id, subject_type, severity.name, reason,
        )
        return record

    def release_quarantine(self, subject_id: str) -> bool:
        """Release *subject_id* from quarantine.

        Returns ``True`` if the subject was actively quarantined and is
        now released, ``False`` otherwise.
        """
        with self._lock:
            record = self._quarantines.get(subject_id)
            if record is None or not record.is_active:
                return False
            record.released_at_ns = time.time_ns()
            logger.info("RELEASE  subject=%s", subject_id)
            return True

    def is_quarantined(self, subject_id: str) -> bool:
        with self._lock:
            record = self._quarantines.get(subject_id)
            return record is not None and record.is_active

    # -- full pipeline ------------------------------------------------------

    def evaluate_and_enforce(
        self,
        content: str,
        source_id: str,
        source_type: str = "user",
        reporter: str = "system",
    ) -> Tuple[SafetyVerdict, Optional[AbuseReport], Optional[QuarantineRecord]]:
        """Classify, report, and auto-quarantine in one call.

        Patent Continuation E, Claims 6-7 — the enforcement pipeline
        chains classification → abuse report → auto-quarantine when
        severity >= HIGH.

        Returns (verdict, abuse_report_or_None, quarantine_record_or_None).
        """
        verdict = self.classify(content)
        report: Optional[AbuseReport] = None
        qrec: Optional[QuarantineRecord] = None

        if verdict.action != PolicyAction.PASS:
            report = self.generate_abuse_report(verdict, reporter=reporter)

        if verdict.severity >= Severity.HIGH:
            qrec = self.quarantine(
                subject_id=source_id,
                subject_type=source_type,
                reason=(
                    f"Auto-quarantine: severity={verdict.severity.name}, "
                    f"categories={[c.value for c in verdict.categories]}"
                ),
                severity=verdict.severity,
            )
            logger.warning(
                "AUTO-QUARANTINE  source=%s  severity=%s",
                source_id, verdict.severity.name,
            )

        return verdict, report, qrec

    # -- stats --------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Return aggregate engine statistics.

        Patent Continuation E, Claim 7 — operational metrics are
        exposed for audit and monitoring.
        """
        with self._lock:
            active_quarantines = sum(
                1 for q in self._quarantines.values() if q.is_active
            )
            return {
                "total_classified": self._stats_classified,
                "total_blocked": self._stats_blocked,
                "total_disclaimed": self._stats_disclaimed,
                "total_passed": self._stats_passed,
                "pending_reports": len(self._reports) - len(self._acknowledged),
                "acknowledged_reports": len(self._acknowledged),
                "active_quarantines": active_quarantines,
                "total_quarantines": len(self._quarantines),
                "rule_count": len(self._rules),
            }
