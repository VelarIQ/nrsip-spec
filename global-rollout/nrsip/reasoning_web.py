"""NRS Reasoning — Web Knowledge Intelligence.

Connects the cognitive system to the entire web:
  - Gap-driven search: epistemic engine finds gaps → generates targeted queries
  - Web fact extraction: fetch pages → NLP pipeline → triples
  - Source credibility: rate domains, weight knowledge by source quality
  - Gated ingestion: every web fact passes through KnowledgeIngestionGate
  - Bayesian evidence: web sources update confidence via BayesianUpdater
  - Curiosity-driven learning: autonomous web exploration to fill knowledge gaps

Builds on the existing WebRetrievalEngine (Brave Search + DuckDuckGo)
but adds the full reasoning-aware intelligence layer.

All transformer-free.  No external ML dependencies.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .reasoning_graph import CausalGraph, GraphEdge, RelationType
from .reasoning_nlp import EnhancedFactExtractor, ExtractedTriple
from .reasoning_governance import KnowledgeIngestionGate, GateVerdict
from .reasoning_bayesian import (
    GraphConfidenceManager, Evidence, EvidenceType, BayesianUpdater,
)
from .web_retrieval import WebRetrievalEngine, SearchResult, RetrievedFact

logger = logging.getLogger("nrs.reasoning-web")


# ── Source Credibility ───────────────────────────────────────────────────────

_DOMAIN_TIERS: Dict[str, float] = {
    "gov": 0.9,
    "edu": 0.85,
    "org": 0.7,
    "nature.com": 0.9,
    "science.org": 0.9,
    "sciencedirect.com": 0.85,
    "springer.com": 0.85,
    "pubmed.ncbi.nlm.nih.gov": 0.9,
    "who.int": 0.9,
    "cdc.gov": 0.9,
    "nasa.gov": 0.9,
    "wikipedia.org": 0.6,
    "britannica.com": 0.7,
    "reuters.com": 0.75,
    "bbc.com": 0.7,
    "nytimes.com": 0.7,
    "arxiv.org": 0.8,
    "stackoverflow.com": 0.5,
    "reddit.com": 0.3,
    "medium.com": 0.35,
    "quora.com": 0.3,
}


@dataclass
class SourceCredibility:
    domain: str
    base_trust: float
    successful_extractions: int = 0
    failed_extractions: int = 0
    facts_accepted: int = 0
    facts_rejected: int = 0
    last_accessed: float = field(default_factory=time.time)

    @property
    def effective_trust(self) -> float:
        total = self.facts_accepted + self.facts_rejected
        if total == 0:
            return self.base_trust
        acceptance_rate = self.facts_accepted / total
        return (self.base_trust + acceptance_rate) / 2.0


class SourceCredibilityTracker:
    """Track and rate web sources for knowledge quality."""

    def __init__(self) -> None:
        self._sources: Dict[str, SourceCredibility] = {}

    def rate_url(self, url: str) -> float:
        domain = self._extract_domain(url)
        cred = self._get_or_create(domain)
        return cred.effective_trust

    def record_outcome(self, url: str, accepted: bool) -> None:
        domain = self._extract_domain(url)
        cred = self._get_or_create(domain)
        if accepted:
            cred.facts_accepted += 1
        else:
            cred.facts_rejected += 1
        cred.last_accessed = time.time()

    def get_profile(self, url: str) -> SourceCredibility:
        domain = self._extract_domain(url)
        return self._get_or_create(domain)

    def top_sources(self, n: int = 10) -> List[SourceCredibility]:
        sources = sorted(self._sources.values(),
                         key=lambda s: s.effective_trust, reverse=True)
        return sources[:n]

    def _extract_domain(self, url: str) -> str:
        m = re.match(r"https?://(?:www\.)?([^/]+)", url)
        return m.group(1) if m else url

    def _get_or_create(self, domain: str) -> SourceCredibility:
        if domain not in self._sources:
            base = 0.5
            for pattern, trust in _DOMAIN_TIERS.items():
                if domain.endswith(pattern) or pattern in domain:
                    base = trust
                    break
            self._sources[domain] = SourceCredibility(
                domain=domain, base_trust=base)
        return self._sources[domain]


# ── Search Query Generator ───────────────────────────────────────────────────

class SearchQueryGenerator:
    """Generate targeted search queries from knowledge gaps.

    Takes the epistemic engine's gap analysis and produces
    queries optimized for filling those specific gaps.
    """

    def from_gaps(self, concept: str,
                  missing_relations: List[str]) -> List[str]:
        queries: List[str] = []

        for gap in missing_relations:
            if "causes" in gap.lower() or "effects" in gap.lower():
                queries.append(f"what causes {concept}")
                queries.append(f"effects of {concept}")
            elif "is_a" in gap.lower():
                queries.append(f"what is {concept}")
                queries.append(f"{concept} definition classification")
            elif "part_of" in gap.lower():
                queries.append(f"{concept} components parts")
            elif "prevents" in gap.lower():
                queries.append(f"how to prevent {concept}")
            elif "enables" in gap.lower():
                queries.append(f"what enables {concept}")
            else:
                queries.append(f"{concept} {gap.replace('No ', '').replace(' relation known', '')}")

        if not queries:
            queries = [
                f"what is {concept}",
                f"{concept} causes effects",
                f"{concept} facts science",
            ]

        return queries[:5]

    def from_concepts(self, concepts: List[str],
                      query_context: str = "") -> List[str]:
        queries: List[str] = []

        if len(concepts) >= 2:
            queries.append(f"relationship between {concepts[0]} and {concepts[1]}")
            queries.append(f"how does {concepts[0]} affect {concepts[1]}")

        for c in concepts[:3]:
            queries.append(f"{c} facts evidence scientific")

        if query_context:
            queries.insert(0, query_context)

        return queries[:5]

    def for_curiosity(self, weak_domains: List[str],
                       frontier_concepts: List[str]) -> List[str]:
        queries: List[str] = []
        for domain in weak_domains[:2]:
            queries.append(f"{domain} key facts principles")
        for concept in frontier_concepts[:3]:
            queries.append(f"{concept} causes effects relationships")
        return queries[:5]


# ── Web Fact Extractor ───────────────────────────────────────────────────────

@dataclass
class WebExtractedFact:
    """A fact extracted from web content with full provenance."""
    triple: ExtractedTriple
    source_url: str
    source_credibility: float
    extraction_method: str
    raw_text: str
    content_hash: str


class WebFactExtractor:
    """Extract structured facts from web content using the NLP pipeline."""

    def __init__(self) -> None:
        self._nlp = EnhancedFactExtractor()

    def extract(self, text: str, source_url: str,
                credibility: float = 0.5,
                domain: str = "web") -> List[WebExtractedFact]:
        text = self._clean_web_text(text)
        triples = self._nlp.extract_from_text(
            text, confidence=credibility * 0.8,
            fact_id=f"web-{hashlib.sha256(source_url.encode()).hexdigest()[:8]}",
            domain=domain,
        )

        results: List[WebExtractedFact] = []
        for triple in triples:
            results.append(WebExtractedFact(
                triple=triple,
                source_url=source_url,
                source_credibility=credibility,
                extraction_method="nlp_pipeline",
                raw_text=text[:200],
                content_hash=hashlib.sha256(
                    f"{triple.subject}|{triple.relation.value}|{triple.obj}".encode()
                ).hexdigest()[:16],
            ))

        return results

    def _clean_web_text(self, text: str) -> str:
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"[^\w\s.,;:!?'\"-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:5000]


# ── Web Knowledge Integrator ─────────────────────────────────────────────────

@dataclass
class WebIntegrationResult:
    """Result of integrating web knowledge into the graph."""
    queries_executed: int = 0
    pages_fetched: int = 0
    facts_extracted: int = 0
    facts_accepted: int = 0
    facts_rejected: int = 0
    new_concepts: List[str] = field(default_factory=list)
    sources_used: List[str] = field(default_factory=list)
    time_ms: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        total = self.facts_accepted + self.facts_rejected
        return self.facts_accepted / total if total > 0 else 0.0


class WebKnowledgeIntegrator:
    """Integrate web knowledge into the reasoning graph with full governance.

    Pipeline:
    1. Generate search queries from knowledge gaps
    2. Fetch web content via WebRetrievalEngine
    3. Extract facts via NLP pipeline
    4. Rate source credibility
    5. Gate every fact through KnowledgeIngestionGate
    6. Update Bayesian confidence with web evidence
    7. Add accepted facts to graph
    """

    def __init__(self, graph: CausalGraph,
                 web_engine: WebRetrievalEngine,
                 gate: KnowledgeIngestionGate,
                 confidence_mgr: Optional[GraphConfidenceManager] = None) -> None:
        self._graph = graph
        self._web = web_engine
        self._gate = gate
        self._confidence = confidence_mgr or GraphConfidenceManager(graph)
        self._credibility = SourceCredibilityTracker()
        self._query_gen = SearchQueryGenerator()
        self._extractor = WebFactExtractor()
        self._seen_hashes: Set[str] = set()

    @property
    def credibility_tracker(self) -> SourceCredibilityTracker:
        return self._credibility

    async def fill_gaps(self, concept: str,
                        missing_relations: List[str],
                        max_queries: int = 3) -> WebIntegrationResult:
        t0 = time.time()
        result = WebIntegrationResult()

        queries = self._query_gen.from_gaps(concept, missing_relations)
        for q in queries[:max_queries]:
            r = await self._execute_query(q)
            result.queries_executed += 1
            result.pages_fetched += r.pages_fetched
            result.facts_extracted += r.facts_extracted
            result.facts_accepted += r.facts_accepted
            result.facts_rejected += r.facts_rejected
            result.new_concepts.extend(r.new_concepts)
            result.sources_used.extend(r.sources_used)

        result.time_ms = (time.time() - t0) * 1000
        return result

    async def research_query(self, query: str,
                              max_results: int = 5) -> WebIntegrationResult:
        t0 = time.time()
        result = await self._execute_query(query, max_results)
        result.time_ms = (time.time() - t0) * 1000
        return result

    async def research_concepts(self, concepts: List[str],
                                 context: str = "",
                                 max_queries: int = 5) -> WebIntegrationResult:
        t0 = time.time()
        result = WebIntegrationResult()

        queries = self._query_gen.from_concepts(concepts, context)
        for q in queries[:max_queries]:
            r = await self._execute_query(q)
            result.queries_executed += 1
            result.pages_fetched += r.pages_fetched
            result.facts_extracted += r.facts_extracted
            result.facts_accepted += r.facts_accepted
            result.facts_rejected += r.facts_rejected
            result.new_concepts.extend(r.new_concepts)
            result.sources_used.extend(r.sources_used)

        result.time_ms = (time.time() - t0) * 1000
        return result

    async def curiosity_explore(self, weak_domains: List[str],
                                 frontier_concepts: List[str],
                                 max_queries: int = 5) -> WebIntegrationResult:
        t0 = time.time()
        result = WebIntegrationResult()

        queries = self._query_gen.for_curiosity(weak_domains, frontier_concepts)
        for q in queries[:max_queries]:
            r = await self._execute_query(q)
            result.queries_executed += 1
            result.pages_fetched += r.pages_fetched
            result.facts_extracted += r.facts_extracted
            result.facts_accepted += r.facts_accepted
            result.facts_rejected += r.facts_rejected
            result.new_concepts.extend(r.new_concepts)
            result.sources_used.extend(r.sources_used)

        result.time_ms = (time.time() - t0) * 1000
        return result

    async def _execute_query(self, query: str,
                              max_results: int = 5) -> WebIntegrationResult:
        result = WebIntegrationResult()
        result.queries_executed = 1

        retrieved = await self._web.retrieve_facts(query, max_facts=max_results)
        result.pages_fetched = len(retrieved)

        for fact in retrieved:
            credibility = self._credibility.rate_url(fact.source_url)

            web_facts = self._extractor.extract(
                fact.text, fact.source_url, credibility)

            for wf in web_facts:
                if wf.content_hash in self._seen_hashes:
                    continue
                self._seen_hashes.add(wf.content_hash)

                result.facts_extracted += 1
                triple = wf.triple

                decision = self._gate.evaluate(
                    source=triple.subject,
                    target=triple.obj,
                    relation=triple.relation,
                    confidence=triple.confidence * credibility,
                    source_type="web_retrieval",
                    domain="web",
                    evidence=f"[{fact.source_url}] {fact.text[:100]}",
                )

                if decision.verdict == GateVerdict.ACCEPT:
                    self._graph.add_edge(
                        triple.subject, triple.obj, triple.relation,
                        triple.confidence * credibility,
                        domain="web",
                        evidence=f"web:{fact.source_url}",
                        fact_id=triple.fact_id,
                    )

                    edge_id = f"{triple.subject.lower()}|{triple.relation.value}|{triple.obj.lower()}"
                    ev = Evidence(
                        evidence_id=f"web-{wf.content_hash}",
                        evidence_type=EvidenceType.DIRECT_OBSERVATION
                        if credibility >= 0.8 else EvidenceType.CONVERSATIONAL,
                        supports=True,
                        strength=credibility,
                        source=fact.source_url,
                        description=fact.text[:200],
                    )
                    self._confidence.add_evidence_for_edge(edge_id, ev, sync_back=True)

                    result.facts_accepted += 1
                    result.new_concepts.extend([triple.subject, triple.obj])
                    self._credibility.record_outcome(fact.source_url, True)
                else:
                    result.facts_rejected += 1
                    self._credibility.record_outcome(fact.source_url, False)

            if fact.source_url not in result.sources_used:
                result.sources_used.append(fact.source_url)

        return result


# ── Web-Augmented Query Handler ──────────────────────────────────────────────

class WebAugmentedReasoner:
    """Use web knowledge to fill gaps identified by the epistemic engine.

    When the system doesn't know enough to answer a question:
    1. Epistemic engine identifies knowledge gaps
    2. Query generator creates targeted searches
    3. Web integrator fetches and ingests new knowledge
    4. System re-reasons with augmented knowledge
    """

    def __init__(self, integrator: WebKnowledgeIntegrator) -> None:
        self._integrator = integrator

    async def augment_for_gaps(self, concepts: List[str],
                                gaps: List[str],
                                query_context: str = "") -> WebIntegrationResult:
        total = WebIntegrationResult()

        for concept in concepts[:3]:
            concept_gaps = [g for g in gaps if concept.lower() in g.lower()]
            if not concept_gaps:
                concept_gaps = gaps[:2]

            r = await self._integrator.fill_gaps(concept, concept_gaps, max_queries=2)
            total.queries_executed += r.queries_executed
            total.pages_fetched += r.pages_fetched
            total.facts_extracted += r.facts_extracted
            total.facts_accepted += r.facts_accepted
            total.facts_rejected += r.facts_rejected
            total.new_concepts.extend(r.new_concepts)
            total.sources_used.extend(r.sources_used)

        if query_context:
            r = await self._integrator.research_query(query_context, max_results=3)
            total.queries_executed += r.queries_executed
            total.pages_fetched += r.pages_fetched
            total.facts_extracted += r.facts_extracted
            total.facts_accepted += r.facts_accepted
            total.facts_rejected += r.facts_rejected
            total.new_concepts.extend(r.new_concepts)
            total.sources_used.extend(r.sources_used)

        return total
