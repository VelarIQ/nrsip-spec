"""NRS Reasoning — Enhanced NLP Pipeline.

Noun-phrase chunking, dependency-pattern templates, coreference-lite
resolution, and clause splitting for much higher triple extraction
yield from prose facts.

Replaces the naive regex extractor with a multi-pass pipeline:
  1. Sentence splitting (handles semicolons, conjunctions, relative clauses)
  2. Coreference resolution (replace pronouns with their antecedents)
  3. Noun-phrase chunking (extract subject/object spans, not single words)
  4. Dependency-pattern matching (SVO, passive, copular, relative)
  5. Quality filtering (minimum confidence, concept length, deduplication)

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import (
    CausalGraph, ExtractedTriple, FactExtractor, RelationType,
    _clean_concept,
)


# ── POS-like tag heuristics (no model, regex-based) ─────────────────────────

_DETERMINERS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "my", "your",
    "his", "her", "its", "our", "their", "some", "any", "no", "every",
    "each", "all", "both", "few", "several", "many", "much",
})

_PREPOSITIONS = frozenset({
    "in", "on", "at", "to", "for", "with", "by", "from", "of", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "among", "within", "without", "about", "against",
    "across", "along", "around", "behind", "beside", "beyond",
    "near", "over", "under", "upon", "towards", "via",
})

_PRONOUNS = frozenset({
    "it", "they", "them", "he", "she", "him", "her", "we", "us",
    "its", "their", "his", "her", "our", "this", "that", "these",
    "those", "which", "who", "whom", "whose",
})

_AUXILIARY = frozenset({
    "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "having",
    "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "need", "dare", "ought",
})

_ADJ_SUFFIXES = ("al", "ous", "ive", "ful", "less", "able", "ible", "ic", "ed")


def _is_likely_noun(word: str) -> bool:
    wl = word.lower()
    if wl in _DETERMINERS or wl in _PREPOSITIONS or wl in _PRONOUNS or wl in _AUXILIARY:
        return False
    if wl.endswith(("ly",)) and len(wl) > 4:
        return False
    return True


# ── Sentence Splitter ────────────────────────────────────────────────────────

def _split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())

    sents = re.split(r"(?<=[.!?;])\s+(?=[A-Z])", text)

    result: List[str] = []
    for s in sents:
        s = s.strip().rstrip(".")
        if not s or len(s) < 8:
            continue

        conjunctions = re.split(
            r",\s*(?:and|but|while|whereas|although|however)\s+",
            s, flags=re.IGNORECASE,
        )
        if len(conjunctions) > 1 and all(len(c) > 15 for c in conjunctions):
            result.extend(c.strip() for c in conjunctions if len(c.strip()) > 8)
        else:
            result.append(s)

    return result


# ── Coreference Resolution (lightweight) ─────────────────────────────────────

def _resolve_coreferences(sentences: List[str]) -> List[str]:
    """Replace pronouns with their most likely antecedent.

    Heuristic: the first multi-word noun phrase in the preceding sentence
    is the antecedent for 'it', 'they', 'this', etc.
    """
    resolved: List[str] = []
    last_subject = ""

    for sent in sentences:
        np = _extract_leading_np(sent)
        if np and len(np) > 3:
            last_subject = np

        if last_subject:
            sent = _replace_pronouns(sent, last_subject)

        resolved.append(sent)

    return resolved


def _extract_leading_np(sent: str) -> str:
    words = sent.split()
    np_words: List[str] = []
    for w in words:
        if w.lower() in _DETERMINERS:
            continue
        if _is_likely_noun(w) or w[0].isupper():
            np_words.append(w)
        else:
            break
        if len(np_words) >= 4:
            break
    return " ".join(np_words)


def _replace_pronouns(sent: str, antecedent: str) -> str:
    words = sent.split()
    result: List[str] = []
    for i, w in enumerate(words):
        if w.lower() in ("it", "this", "they", "these"):
            if i == 0 or (i > 0 and words[i - 1].lower() in _AUXILIARY):
                result.append(antecedent)
                continue
        result.append(w)
    return " ".join(result)


# ── Noun-Phrase Chunker ──────────────────────────────────────────────────────

_NP_PATTERN = re.compile(
    r"(?:(?:the|a|an|this|that|these|those|its|their|his|her|our|my|your)\s+)?"
    r"(?:(?:[a-z]+-)?(?:[a-z]+(?:al|ous|ive|ic|ed|ing|ary|ory)\s+))*"
    r"(?:[A-Za-z][a-z]+(?:\s+[A-Za-z][a-z]+){0,4})"
    r"(?:\s+(?:of|for|in|on|with|from|by)\s+"
    r"(?:(?:the|a|an)\s+)?[A-Za-z][a-z]+(?:\s+[A-Za-z][a-z]+){0,2})?",
    re.IGNORECASE,
)


def _extract_noun_phrases(text: str) -> List[str]:
    matches = _NP_PATTERN.findall(text)
    phrases: List[str] = []
    for m in matches:
        cleaned = _clean_concept(m)
        if cleaned and len(cleaned) > 2:
            phrases.append(cleaned)
    return phrases


# ── Dependency-Pattern Templates ─────────────────────────────────────────────

@dataclass
class SVO:
    subject: str
    verb: str
    obj: str
    relation: RelationType
    confidence_modifier: float = 1.0


_VERB_RELATION_MAP: Dict[str, Tuple[RelationType, float]] = {
    "cause": (RelationType.CAUSES, 1.0),
    "causes": (RelationType.CAUSES, 1.0),
    "caused": (RelationType.CAUSES, 0.95),
    "lead": (RelationType.CAUSES, 0.9),
    "leads": (RelationType.CAUSES, 0.9),
    "result": (RelationType.CAUSES, 0.85),
    "results": (RelationType.CAUSES, 0.85),
    "produce": (RelationType.PRODUCES, 1.0),
    "produces": (RelationType.PRODUCES, 1.0),
    "generate": (RelationType.PRODUCES, 0.9),
    "generates": (RelationType.PRODUCES, 0.9),
    "create": (RelationType.PRODUCES, 0.85),
    "creates": (RelationType.PRODUCES, 0.85),
    "prevent": (RelationType.PREVENTS, 1.0),
    "prevents": (RelationType.PREVENTS, 1.0),
    "block": (RelationType.PREVENTS, 0.9),
    "blocks": (RelationType.PREVENTS, 0.9),
    "stop": (RelationType.PREVENTS, 0.85),
    "stops": (RelationType.PREVENTS, 0.85),
    "inhibit": (RelationType.INHIBITS, 1.0),
    "inhibits": (RelationType.INHIBITS, 1.0),
    "suppress": (RelationType.INHIBITS, 0.9),
    "suppresses": (RelationType.INHIBITS, 0.9),
    "reduce": (RelationType.INHIBITS, 0.8),
    "reduces": (RelationType.INHIBITS, 0.8),
    "require": (RelationType.REQUIRES, 1.0),
    "requires": (RelationType.REQUIRES, 1.0),
    "need": (RelationType.REQUIRES, 0.9),
    "needs": (RelationType.REQUIRES, 0.9),
    "depend": (RelationType.REQUIRES, 0.85),
    "depends": (RelationType.REQUIRES, 0.85),
    "enable": (RelationType.ENABLES, 1.0),
    "enables": (RelationType.ENABLES, 1.0),
    "allow": (RelationType.ENABLES, 0.9),
    "allows": (RelationType.ENABLES, 0.9),
    "facilitate": (RelationType.ENABLES, 0.85),
    "facilitates": (RelationType.ENABLES, 0.85),
    "contain": (RelationType.PART_OF, 0.8),
    "contains": (RelationType.PART_OF, 0.8),
    "include": (RelationType.PART_OF, 0.75),
    "includes": (RelationType.PART_OF, 0.75),
    "involve": (RelationType.PART_OF, 0.7),
    "involves": (RelationType.PART_OF, 0.7),
    "contradict": (RelationType.CONTRADICTS, 1.0),
    "contradicts": (RelationType.CONTRADICTS, 1.0),
    "oppose": (RelationType.CONTRADICTS, 0.85),
    "opposes": (RelationType.CONTRADICTS, 0.85),
    "precede": (RelationType.PRECEDES, 0.9),
    "precedes": (RelationType.PRECEDES, 0.9),
    "correlate": (RelationType.CORRELATES, 0.8),
    "correlates": (RelationType.CORRELATES, 0.8),
    "associate": (RelationType.CORRELATES, 0.75),
    "increase": (RelationType.CAUSES, 0.7),
    "increases": (RelationType.CAUSES, 0.7),
    "decrease": (RelationType.INHIBITS, 0.7),
    "decreases": (RelationType.INHIBITS, 0.7),
    "trigger": (RelationType.CAUSES, 0.9),
    "triggers": (RelationType.CAUSES, 0.9),
    "promote": (RelationType.ENABLES, 0.8),
    "promotes": (RelationType.ENABLES, 0.8),
    "damage": (RelationType.CAUSES, 0.75),
    "damages": (RelationType.CAUSES, 0.75),
    "destroy": (RelationType.CAUSES, 0.8),
    "destroys": (RelationType.CAUSES, 0.8),
    "improve": (RelationType.ENABLES, 0.8),
    "improves": (RelationType.ENABLES, 0.8),
    "weaken": (RelationType.INHIBITS, 0.8),
    "weakens": (RelationType.INHIBITS, 0.8),
    "strengthen": (RelationType.ENABLES, 0.8),
    "strengthens": (RelationType.ENABLES, 0.8),
    "accelerate": (RelationType.CAUSES, 0.8),
    "accelerates": (RelationType.CAUSES, 0.8),
    "slow": (RelationType.INHIBITS, 0.7),
    "slows": (RelationType.INHIBITS, 0.7),
    "convert": (RelationType.PRODUCES, 0.85),
    "converts": (RelationType.PRODUCES, 0.85),
    "transform": (RelationType.PRODUCES, 0.85),
    "transforms": (RelationType.PRODUCES, 0.85),
    "orbit": (RelationType.CORRELATES, 0.8),
    "orbits": (RelationType.CORRELATES, 0.8),
    "affect": (RelationType.CAUSES, 0.75),
    "affects": (RelationType.CAUSES, 0.75),
    "influence": (RelationType.CAUSES, 0.7),
    "influences": (RelationType.CAUSES, 0.7),
    "support": (RelationType.ENABLES, 0.8),
    "supports": (RelationType.ENABLES, 0.8),
    "protect": (RelationType.PREVENTS, 0.8),
    "protects": (RelationType.PREVENTS, 0.8),
    "regulate": (RelationType.CAUSES, 0.75),
    "regulates": (RelationType.CAUSES, 0.75),
    "control": (RelationType.CAUSES, 0.7),
    "controls": (RelationType.CAUSES, 0.7),
    "drive": (RelationType.CAUSES, 0.8),
    "drives": (RelationType.CAUSES, 0.8),
    "power": (RelationType.ENABLES, 0.8),
    "powers": (RelationType.ENABLES, 0.8),
    "fuel": (RelationType.ENABLES, 0.75),
    "fuels": (RelationType.ENABLES, 0.75),
    "emit": (RelationType.PRODUCES, 0.85),
    "emits": (RelationType.PRODUCES, 0.85),
    "absorb": (RelationType.REQUIRES, 0.7),
    "absorbs": (RelationType.REQUIRES, 0.7),
    "connect": (RelationType.CORRELATES, 0.7),
    "connects": (RelationType.CORRELATES, 0.7),
    "link": (RelationType.CORRELATES, 0.7),
    "links": (RelationType.CORRELATES, 0.7),
    "help": (RelationType.ENABLES, 0.7),
    "helps": (RelationType.ENABLES, 0.7),
    "harm": (RelationType.CAUSES, 0.75),
    "harms": (RelationType.CAUSES, 0.75),
    "form": (RelationType.PRODUCES, 0.7),
    "forms": (RelationType.PRODUCES, 0.7),
    "provide": (RelationType.ENABLES, 0.7),
    "provides": (RelationType.ENABLES, 0.7),
    "use": (RelationType.REQUIRES, 0.7),
    "uses": (RelationType.REQUIRES, 0.7),
    "comprise": (RelationType.PART_OF, 0.8),
    "comprises": (RelationType.PART_OF, 0.8),
}


# Active SVO: "X verb Y"
_SVO_ACTIVE = re.compile(
    r"^(.+?)\s+"
    r"(?:can|may|will|would|could|should|must|often|usually|sometimes|generally|typically)?\s*"
    r"(\w+(?:s|es|ed|ing)?)\s+"
    r"(.+?)$",
    re.IGNORECASE,
)

# Passive: "Y is/are verb-ed by X"
_SVO_PASSIVE = re.compile(
    r"^(.+?)\s+(?:is|are|was|were)\s+(\w+ed)\s+by\s+(.+?)$",
    re.IGNORECASE,
)

# Copular with "due to": "Y is due to X"
_DUE_TO = re.compile(
    r"^(.+?)\s+(?:is|are|was|were)\s+(?:due|attributed|owing)\s+to\s+(.+?)$",
    re.IGNORECASE,
)

# "When X, Y" / "If X, then Y"
_CONDITIONAL = re.compile(
    r"^(?:when|if|whenever|once)\s+(.+?)\s*,\s*(?:then\s+)?(.+?)$",
    re.IGNORECASE,
)

# "X, which verb Y"
_RELATIVE = re.compile(
    r"^(.+?)\s*,\s*which\s+(\w+(?:s|es|ed)?)\s+(.+?)$",
    re.IGNORECASE,
)

# Copular: "X is/are a/the Y" → IS_A
_COPULAR_ISA = re.compile(
    r"^(.+?)\s+(?:is|are|was|were)\s+(?:a|an|the)\s+(.+?)$",
    re.IGNORECASE,
)

# "X is known as Y" / "X is called Y"
_COPULAR_ALIAS = re.compile(
    r"^(.+?)\s+(?:is|are)\s+(?:known as|called|named|referred to as|termed)\s+(.+?)$",
    re.IGNORECASE,
)


def _extract_svo(sent: str) -> List[SVO]:
    results: List[SVO] = []

    m = _SVO_PASSIVE.match(sent)
    if m:
        obj_raw, verb, subj_raw = m.group(1), m.group(2), m.group(3)
        base_verb = re.sub(r"ed$", "", verb.lower())
        for v, (rel, mod) in _VERB_RELATION_MAP.items():
            if v.startswith(base_verb) or base_verb.startswith(v[:4]):
                subj = _clean_concept(subj_raw)
                obj = _clean_concept(obj_raw)
                if subj and obj and subj != obj:
                    results.append(SVO(subj, verb, obj, rel, mod))
                break

    m = _DUE_TO.match(sent)
    if m:
        effect, cause = _clean_concept(m.group(1)), _clean_concept(m.group(2))
        if cause and effect and cause != effect:
            results.append(SVO(cause, "causes", effect, RelationType.CAUSES, 0.85))

    m = _CONDITIONAL.match(sent)
    if m:
        condition, consequence = _clean_concept(m.group(1)), _clean_concept(m.group(2))
        if condition and consequence and condition != consequence:
            results.append(SVO(condition, "enables", consequence, RelationType.ENABLES, 0.75))

    m = _RELATIVE.match(sent)
    if m:
        subj_raw, verb, obj_raw = m.group(1), m.group(2), m.group(3)
        subj = _clean_concept(subj_raw)
        obj = _clean_concept(obj_raw)
        lookup = _VERB_RELATION_MAP.get(verb.lower())
        if lookup and subj and obj and subj != obj:
            results.append(SVO(subj, verb, obj, lookup[0], lookup[1] * 0.9))

    m = _COPULAR_ISA.match(sent)
    if m:
        subj = _clean_concept(m.group(1))
        obj = _clean_concept(m.group(2))
        if subj and obj and len(subj) > 2 and len(obj) > 2 and subj != obj:
            key = f"{subj}|is_a|{obj}"
            if not any(s.subject == subj and s.obj == obj and s.relation == RelationType.IS_A
                       for s in results):
                results.append(SVO(subj, "is", obj, RelationType.IS_A, 0.8))

    m = _COPULAR_ALIAS.match(sent)
    if m:
        subj = _clean_concept(m.group(1))
        obj = _clean_concept(m.group(2))
        if subj and obj and subj != obj:
            results.append(SVO(subj, "is", obj, RelationType.IS_A, 0.85))

    words = sent.split()
    for i, w in enumerate(words):
        lookup = _VERB_RELATION_MAP.get(w.lower())
        if not lookup:
            continue
        if i < 1 or i >= len(words) - 1:
            continue
        subj_raw = " ".join(words[:i])
        obj_raw = " ".join(words[i + 1:])
        subj = _clean_concept(subj_raw)
        obj = _clean_concept(obj_raw)
        if subj and obj and len(subj) > 2 and len(obj) > 2 and subj != obj:
            already = any(s.subject == subj and s.obj == obj and s.relation == lookup[0]
                          for s in results)
            if not already:
                results.append(SVO(subj, w, obj, lookup[0], lookup[1]))
                break

    return results


# ── Enhanced Fact Extractor ──────────────────────────────────────────────────

class EnhancedFactExtractor:
    """Multi-pass NLP pipeline for triple extraction from prose.

    Pipeline:
    1. Split text into sentences (handles conjunctions, semicolons)
    2. Resolve coreferences (replace pronouns with antecedents)
    3. Extract SVOs via dependency-pattern templates
    4. Fall back to the original regex extractor for unmatched sentences
    5. Deduplicate and filter
    """

    def __init__(self) -> None:
        self._fallback = FactExtractor()

    def extract_from_text(self, text: str, confidence: float = 0.5,
                          fact_id: str = "", domain: str = "") -> List[ExtractedTriple]:
        sentences = _split_sentences(text)
        sentences = _resolve_coreferences(sentences)

        triples: List[ExtractedTriple] = []
        seen: Set[str] = set()

        for sent in sentences:
            svos = _extract_svo(sent)
            for svo in svos:
                key = f"{svo.subject}|{svo.relation.value}|{svo.obj}"
                if key in seen:
                    continue
                seen.add(key)
                triples.append(ExtractedTriple(
                    subject=svo.subject, relation=svo.relation, obj=svo.obj,
                    confidence=confidence * svo.confidence_modifier,
                    evidence=sent, fact_id=fact_id, domain=domain,
                ))

            if not svos:
                fallback_triples = self._fallback.extract_from_text(
                    sent, confidence, fact_id, domain,
                )
                for t in fallback_triples:
                    key = f"{t.subject}|{t.relation.value}|{t.obj}"
                    if key not in seen:
                        seen.add(key)
                        triples.append(t)

        return triples

    def extract_from_facts(self, facts: List[Dict[str, Any]],
                           domain: str = "") -> List[ExtractedTriple]:
        all_triples: List[ExtractedTriple] = []
        for fact in facts:
            text = fact.get("text", "")
            conf = fact.get("confidence", 0.5)
            fid = fact.get("id", "")
            d = domain or fact.get("domain", "")
            triples = self.extract_from_text(text, conf, fid, d)
            all_triples.extend(triples)
        return all_triples

    def populate_graph(self, graph: CausalGraph,
                       facts: List[Dict[str, Any]],
                       domain: str = "") -> int:
        triples = self.extract_from_facts(facts, domain)
        for t in triples:
            graph.add_edge(
                source=t.subject, target=t.obj, relation=t.relation,
                confidence=t.confidence, domain=t.domain,
                evidence=t.evidence, fact_id=t.fact_id,
            )
        return len(triples)
