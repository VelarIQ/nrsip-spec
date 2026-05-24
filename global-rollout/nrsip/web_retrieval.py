"""NRS Web Retrieval Engine -- PVS-4 live data access through NRSIP overlay.

Two-mode retrieval:
  1. Search API (Brave Search) for structured discovery -- query -> ranked URLs + snippets
  2. Direct HTTP crawl for deep page reading -- URL -> extracted clean text

This is NOT an LLM. This is the NRS knowledge acquisition layer that feeds
validated facts into the lobe processors for reasoning.

Patent-covered: PVS-4 Web Retrieval, NRSIP Overlay Data Access.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse, parse_qs

import httpx

logger = logging.getLogger("nrs.web-retrieval")

BRAVE_API_KEY = os.environ.get("BRAVE_SEARCH_API_KEY", "")
BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
WOLFRAM_APP_ID = os.environ.get("WOLFRAM_APP_ID", "")
DDG_API_URL = "https://api.duckduckgo.com/"
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
ACADEMIC_UA = "PRISM-NRS/2.0 (https://velariq.ai; team@velariq.ai)"
MAX_CRAWL_BYTES = 200_000
CRAWL_TIMEOUT = 8.0
SEARCH_TIMEOUT = 5.0

SOURCE_CREDIBILITY_TIERS: Dict[str, float] = {
    # ── Existing ──
    "pubmed": 0.92, "clinicaltrials": 0.90, "openfda": 0.88,
    "arxiv": 0.88, "semantic_scholar": 0.87,
    "courtlistener": 0.88, "congress": 0.87,
    "fred": 0.92, "world_bank": 0.88, "sec_edgar": 0.87,
    "wolfram_short": 0.93, "wolfram_full": 0.90,
    "wikipedia": 0.78, "wikidata": 0.82,
    "geonames": 0.85, "oeis": 0.92, "nominatim": 0.80,
    "stackexchange": 0.72, "newsapi": 0.68, "gdelt": 0.65,
    "github": 0.70,
    "ddg_api_abstract": 0.72, "ddg_api_answer": 0.70, "ddg_api_topic": 0.65,
    "ddg_api_subtopic": 0.63, "ddg_html": 0.55, "brave_search": 0.60,
    "crawl": 0.45,
    # ── Government / Official ──
    "data_gov": 0.88, "eu_open_data": 0.87, "oecd": 0.90, "imf": 0.90,
    "un_data": 0.89, "who_gho": 0.91, "noaa": 0.90, "usgs": 0.91,
    "nasa": 0.90, "uk_parliament": 0.87, "eurlex": 0.88,
    "federal_register": 0.88, "epa": 0.87, "bls": 0.90, "census": 0.89,
    "fao": 0.88, "eurostat": 0.89, "uspto": 0.87, "eia": 0.88,
    # ── Academic / Scientific ──
    "crossref": 0.88, "dblp": 0.86, "biorxiv": 0.82, "medrxiv": 0.82,
    "chebi": 0.89, "uniprot": 0.90, "genbank": 0.90, "kegg": 0.89,
    "materials_project": 0.88, "ads_nasa": 0.88, "inspire_hep": 0.87,
    "zbmath": 0.87, "springer": 0.86, "plos": 0.85, "doaj": 0.82,
    "openalex": 0.86, "core_ac": 0.80, "pdb": 0.90, "orcid": 0.85,
    "ror": 0.86, "gutenberg": 0.78,
    # ── Financial / Business ──
    "alpha_vantage": 0.82, "opencorporates": 0.80, "ecb": 0.90,
    "coingecko": 0.75, "quandl": 0.84, "bis": 0.89, "iex": 0.80,
    # ── Technical / Developer ──
    "crates_io": 0.78, "rubygems": 0.76, "hex_pm": 0.76,
    "packagist": 0.76, "nuget": 0.77, "conda_forge": 0.77,
    "cpan": 0.75, "hackage": 0.76, "w3c": 0.85,
    # ── Real-Time / News ──
    "event_registry": 0.72, "common_crawl": 0.60, "wayback": 0.70,
    "rss_feed": 0.55, "ap_news": 0.80,
    # ── Knowledge Bases ──
    "dbpedia": 0.82, "conceptnet": 0.78, "wordnet": 0.88,
    "yago": 0.83, "umls": 0.90,
}

SEARCH_CACHE_TTL_SEC: Dict[str, int] = {
    "news": 3600,
    "general": 86400,
    "factual": 86400 * 7,
}
DEFAULT_CACHE_TTL = 86400

DOMAIN_SOURCE_MAP: Dict[str, List[str]] = {
    "medical": ["pubmed", "openfda", "clinicaltrials", "who_gho", "chebi",
                 "uniprot", "medrxiv", "umls"],
    "legal": ["courtlistener", "congress", "eurlex", "federal_register",
              "uk_parliament"],
    "science": ["arxiv", "semantic_scholar", "pubmed", "crossref", "biorxiv",
                "openalex", "springer", "plos", "doaj", "core_ac", "nature"],
    "mathematics": ["wolfram", "oeis", "arxiv", "zbmath"],
    "financial": ["fred", "sec_edgar", "world_bank", "ecb", "imf", "bis",
                  "alpha_vantage", "coingecko", "quandl", "opencorporates"],
    "history": ["wikipedia", "wikidata", "ddg_api", "gutenberg", "wayback"],
    "geography": ["geonames", "nominatim", "wikidata", "fao", "eurostat",
                  "census"],
    "technology": ["github", "stackexchange", "arxiv", "crates_io", "nuget",
                   "conda_forge", "rubygems", "hex_pm", "packagist", "w3c"],
    "programming": ["github", "stackexchange", "arxiv", "crates_io",
                    "rubygems", "hex_pm", "packagist", "nuget",
                    "conda_forge", "cpan", "hackage"],
    "news": ["newsapi", "gdelt", "wikinews", "event_registry", "ap_news",
             "rss_feed"],
    "general": ["ddg_api", "wikipedia", "wikidata", "conceptnet", "dbpedia"],
    "biology": ["pubmed", "uniprot", "genbank", "kegg", "pdb", "biorxiv",
                "chebi"],
    "chemistry": ["chebi", "pubmed", "materials_project", "pdb"],
    "physics": ["arxiv", "inspire_hep", "ads_nasa", "materials_project"],
    "astronomy": ["ads_nasa", "nasa", "arxiv"],
    "environment": ["epa", "noaa", "fao", "eia", "who_gho"],
    "economics": ["fred", "world_bank", "imf", "oecd", "ecb", "bis", "bls",
                  "eurostat"],
    "engineering": ["arxiv", "dblp", "materials_project", "w3c", "springer"],
    "philosophy": ["wikipedia", "wikidata", "gutenberg", "conceptnet"],
    "government": ["data_gov", "federal_register", "congress", "census",
                   "uk_parliament", "eurlex", "eu_open_data"],
    "patents": ["uspto", "wikidata"],
    "energy": ["eia", "noaa", "epa"],
    "crypto": ["coingecko", "github"],
}


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))


@dataclass
class RetrievedFact:
    text: str
    source_url: str
    confidence: float
    domain: str
    retrieval_method: str
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    content_hash: str = ""

    def __post_init__(self):
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.text.encode()).hexdigest()[:16]


class WebRetrievalEngine:
    """Multi-source web retrieval for NRS knowledge acquisition.

    Search cascade: Brave (if key) -> DDG API -> DDG HTML -> Wikipedia.
    Wolfram Alpha provides computational/factual enrichment in parallel.
    """

    def __init__(self, api_key: str = "", wolfram_id: str = "",
                 http_client: Optional[httpx.AsyncClient] = None):
        self._api_key = api_key or BRAVE_API_KEY
        self._wolfram_id = wolfram_id or WOLFRAM_APP_ID
        self._client = http_client
        self._client_loop_id: Optional[int] = None
        self._search_count = 0
        self._crawl_count = 0
        self._failures = 0
        self._cache_hits = 0
        self._search_cache: Dict[str, Tuple[float, List[SearchResult]]] = {}
        self._fact_cache: Dict[str, Tuple[float, List["RetrievedFact"]]] = {}

    async def _get_client(self) -> httpx.AsyncClient:
        import asyncio as _aio

        loop_id: Optional[int] = None
        try:
            loop_id = id(_aio.get_running_loop())
        except RuntimeError:
            loop_id = None

        if self._client is not None:
            client_closed = bool(getattr(self._client, "is_closed", False))
            loop_mismatch = self._client_loop_id is not None and self._client_loop_id != loop_id
            if client_closed or loop_mismatch:
                try:
                    await self._client.aclose()
                except Exception:
                    pass
                self._client = None
                self._client_loop_id = None

        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=CRAWL_TIMEOUT,
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
            )
            self._client_loop_id = loop_id
        return self._client

    def _cache_key(self, query: str, locale: str = "") -> str:
        norm = re.sub(r"\s+", " ", query.lower().strip())
        return hashlib.sha256(f"{norm}|{locale}".encode()).hexdigest()[:24]

    def _check_cache(self, key: str, cache: dict, ttl: int) -> Optional[list]:
        entry = cache.get(key)
        if entry is None:
            return None
        ts, data = entry
        if time.time() - ts > ttl:
            del cache[key]
            return None
        self._cache_hits += 1
        return data

    @staticmethod
    def _offline() -> bool:
        return os.environ.get("NRS_OFFLINE", "").lower() in (
            "1", "true", "yes",
        )

    async def search(self, query: str, count: int = 5,
                     locale: str = "") -> List[SearchResult]:
        """Search cascade: Brave -> DDG API -> DDG HTML -> Wikipedia."""
        if self._offline():
            return []
        self._search_count += 1

        ck = self._cache_key(query, locale)
        cached = self._check_cache(ck, self._search_cache, DEFAULT_CACHE_TTL)
        if cached is not None:
            logger.debug("Search cache hit for: %s", query[:60])
            return cached[:count]

        results = []
        if self._api_key:
            results = await self._brave_search(query, count, locale=locale)

        if not results:
            results = await self._ddg_api_search(query, count)

        if not results:
            results = await self._fallback_search(query, count, locale=locale)

        if not results:
            results = await self._wikipedia_search(query, count)

        if results:
            self._search_cache[ck] = (time.time(), results)
            if len(self._search_cache) > 500:
                oldest = min(self._search_cache, key=lambda k: self._search_cache[k][0])
                del self._search_cache[oldest]

        return results

    async def _brave_search(self, query: str, count: int,
                            locale: str = "") -> List[SearchResult]:
        client = await self._get_client()
        try:
            params = {"q": query, "count": count, "text_decorations": False}
            if locale:
                lang = locale.split("-")[0] if "-" in locale else locale
                params["search_lang"] = lang
                if "-" in locale:
                    country = locale.split("-")[1].upper()
                    params["country"] = country
            resp = await client.get(
                BRAVE_SEARCH_URL,
                params=params,
                headers={"X-Subscription-Token": self._api_key, "Accept": "application/json"},
                timeout=SEARCH_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()

            results = []
            for item in data.get("web", {}).get("results", [])[:count]:
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("description", ""),
                    source="brave_search",
                ))
            return results
        except Exception as e:
            logger.warning("Brave search failed: %s, falling back", e)
            self._failures += 1
            return []

    async def _ddg_api_search(self, query: str, count: int) -> List[SearchResult]:
        """DuckDuckGo Instant Answer API -- JSON endpoint, no scraping needed."""
        client = await self._get_client()
        try:
            resp = await client.get(DDG_API_URL, params={
                "q": query, "format": "json", "no_html": "1",
                "skip_disambig": "1", "no_redirect": "1",
            }, timeout=SEARCH_TIMEOUT)
            if resp.status_code != 200:
                return []
            data = resp.json()
            results: List[SearchResult] = []

            abstract = data.get("Abstract", "")
            abstract_url = data.get("AbstractURL", "")
            abstract_source = data.get("AbstractSource", "")
            if abstract and len(abstract) > 30:
                results.append(SearchResult(
                    title=f"{abstract_source}: {data.get('Heading', query)}" if abstract_source else query,
                    url=abstract_url or f"https://duckduckgo.com/?q={query}",
                    snippet=abstract[:500],
                    source="ddg_api_abstract",
                ))

            answer = data.get("Answer", "")
            if answer and len(answer) > 20:
                results.append(SearchResult(
                    title=f"DDG Answer: {query}",
                    url=f"https://duckduckgo.com/?q={query}",
                    snippet=answer[:500],
                    source="ddg_api_answer",
                ))

            for topic in data.get("RelatedTopics", [])[:count]:
                if isinstance(topic, dict):
                    text = topic.get("Text", "")
                    url = topic.get("FirstURL", "")
                    if text and len(text) > 30 and url:
                        results.append(SearchResult(
                            title=text.split(" - ")[0][:80] if " - " in text else text[:80],
                            url=url,
                            snippet=text[:500],
                            source="ddg_api_topic",
                        ))
                    for sub in topic.get("Topics", []):
                        if isinstance(sub, dict) and sub.get("Text"):
                            results.append(SearchResult(
                                title=sub.get("Text", "")[:80],
                                url=sub.get("FirstURL", ""),
                                snippet=sub.get("Text", "")[:500],
                                source="ddg_api_subtopic",
                            ))

            return results[:count]
        except Exception as e:
            logger.debug("DDG API search failed: %s", e)
            return []

    async def _wolfram_search(self, query: str, count: int) -> List[SearchResult]:
        """Wolfram Alpha API -- computational knowledge for factual/scientific queries."""
        if not self._wolfram_id:
            return []
        try:
            wa_client = httpx.AsyncClient(timeout=SEARCH_TIMEOUT, follow_redirects=True)
            try:
                short_resp = await wa_client.get(
                    "https://api.wolframalpha.com/v1/result",
                    params={"appid": self._wolfram_id, "i": query},
                )
                short_answer = ""
                if short_resp.status_code == 200:
                    short_answer = short_resp.text.strip()

                full_resp = await wa_client.get(
                    "https://api.wolframalpha.com/v2/query",
                    params={
                        "appid": self._wolfram_id, "input": query,
                        "format": "plaintext", "output": "json",
                    },
                )
                results: List[SearchResult] = []

                if short_answer and len(short_answer) > 5:
                    results.append(SearchResult(
                        title=f"Wolfram|Alpha: {query[:60]}",
                        url=f"https://www.wolframalpha.com/input?i={query}",
                        snippet=short_answer[:500],
                        source="wolfram_short",
                    ))

                if full_resp.status_code == 200:
                    data = full_resp.json()
                    pods = data.get("queryresult", {}).get("pods", [])
                    for pod in pods:
                        pod_title = pod.get("title", "")
                        if pod_title.lower() in ("input", "input interpretation"):
                            continue
                        for subpod in pod.get("subpods", []):
                            plaintext = subpod.get("plaintext", "")
                            if plaintext and len(plaintext) > 10:
                                results.append(SearchResult(
                                    title=f"Wolfram|Alpha ({pod_title})",
                                    url=f"https://www.wolframalpha.com/input?i={query}",
                                    snippet=plaintext[:500],
                                    source="wolfram_full",
                                ))
                                if len(results) >= count:
                                    break
                        if len(results) >= count:
                            break

                return results[:count]
            finally:
                await wa_client.aclose()
        except Exception as e:
            logger.debug("Wolfram search failed: %s", e)
            return []

    async def _fallback_search(self, query: str, count: int,
                               locale: str = "") -> List[SearchResult]:
        """DuckDuckGo HTML scrape fallback when no API key is available."""
        import asyncio as _aio
        client = await self._get_client()
        params = {"q": query}
        if locale:
            params["kl"] = locale.replace("-", "_")

        for attempt in range(3):
            try:
                resp = await client.get(
                    "https://html.duckduckgo.com/html/",
                    params=params,
                    headers={"User-Agent": USER_AGENT},
                    timeout=SEARCH_TIMEOUT,
                )
                if resp.status_code == 202:
                    await _aio.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                html = resp.text

                results = []
                for match in re.finditer(
                    r'<a rel="nofollow" class="result__a" href="([^"]+)"[^>]*>(.*?)</a>.*?'
                    r'<a class="result__snippet"[^>]*>(.*?)</a>',
                    html, re.DOTALL,
                ):
                    if len(results) >= count:
                        break
                    raw_url = match.group(1)
                    url = self._decode_ddg_url(raw_url)
                    title = re.sub(r"<[^>]+>", "", match.group(2)).strip()
                    snippet = re.sub(r"<[^>]+>", "", match.group(3)).strip()
                    if url and title:
                        results.append(SearchResult(
                            title=title, url=url, snippet=snippet, source="ddg_html",
                        ))
                if results:
                    return results
                await _aio.sleep(0.5 * (attempt + 1))
            except Exception as e:
                if attempt >= 2:
                    logger.warning("Fallback search failed after 3 attempts: %s", e)
                    self._failures += 1
                    return []
                await _aio.sleep(0.5)
        return []

    async def _wikipedia_search(self, query: str, count: int) -> List[SearchResult]:
        """Wikipedia API fallback -- reliable from any IP."""
        try:
            wiki_ua = "PRISM-NRS/2.0 (https://velariq.ai; team@velariq.ai)"
            async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT, headers={"User-Agent": wiki_ua}) as wc:
                resp = await wc.get("https://en.wikipedia.org/w/api.php", params={
                    "action": "query", "list": "search", "srsearch": query,
                    "format": "json", "srlimit": count, "utf8": "1",
                })
                if resp.status_code != 200:
                    return []
                data = resp.json()
                items = data.get("query", {}).get("search", [])
                results = []
                for item in items[:count]:
                    title = item.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", item.get("snippet", "")).strip()
                    url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                    if title and snippet:
                        results.append(SearchResult(
                            title=title, url=url, snippet=snippet, source="wikipedia",
                        ))

                for sr in results[:2]:
                    try:
                        summary = await wc.get(
                            f"https://en.wikipedia.org/api/rest_v1/page/summary/{sr.title.replace(' ', '_')}")
                        if summary.status_code == 200:
                            extract = summary.json().get("extract", "")
                            if extract and len(extract) > len(sr.snippet):
                                sr.snippet = extract[:500]
                    except Exception as exc:
                        logger.debug("Wikipedia summary enrichment failed for '%s': %s", sr.title, exc)

                return results
        except Exception as e:
            logger.warning("Wikipedia search failed: %s", e)
            return []

    @staticmethod
    def _decode_ddg_url(raw: str) -> str:
        """DuckDuckGo wraps result URLs in a redirect. Extract the real target."""
        if "uddg=" in raw:
            parsed = parse_qs(urlparse(raw).query)
            targets = parsed.get("uddg", [])
            if targets:
                return unquote(targets[0])
        if raw.startswith("//"):
            return "https:" + raw
        return raw

    # ── Domain-Specific Sources ────────────────────────────────────────────

    async def _src_client(self) -> httpx.AsyncClient:
        """Lightweight client for API-only calls (academic UA, no browser UA)."""
        return httpx.AsyncClient(
            timeout=SEARCH_TIMEOUT, follow_redirects=True,
            headers={"User-Agent": ACADEMIC_UA},
        )

    async def _pubmed_search(self, query: str, count: int) -> List[SearchResult]:
        """PubMed/NCBI -- biomedical literature (free, no key)."""
        try:
            async with await self._src_client() as c:
                sr = await c.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                                 params={"db": "pubmed", "term": query, "retmax": count,
                                         "retmode": "json", "sort": "relevance"})
                if sr.status_code != 200:
                    return []
                ids = sr.json().get("esearchresult", {}).get("idlist", [])
                if not ids:
                    return []
                detail = await c.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                                     params={"db": "pubmed", "id": ",".join(ids),
                                             "retmode": "json"})
                if detail.status_code != 200:
                    return []
                results = []
                for uid in ids[:count]:
                    doc = detail.json().get("result", {}).get(uid, {})
                    title = doc.get("title", "")
                    snippet = f"{title}. {doc.get('source', '')} ({doc.get('pubdate', '')})."
                    if doc.get("authors"):
                        snippet += f" Authors: {', '.join(a.get('name','') for a in doc['authors'][:3])}."
                    results.append(SearchResult(
                        title=title, url=f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
                        snippet=snippet[:500], source="pubmed"))
                return results
        except Exception as e:
            logger.debug("PubMed search failed: %s", e)
            return []

    async def _openfda_search(self, query: str, count: int) -> List[SearchResult]:
        """OpenFDA -- drug info, adverse events, recalls (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.fda.gov/drug/label.json",
                                   params={"search": query, "limit": min(count, 5)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("results", [])[:count]:
                    name = (item.get("openfda", {}).get("brand_name", [""])[0]
                            or item.get("openfda", {}).get("generic_name", [""])[0])
                    purpose = " ".join(item.get("purpose", []))[:200]
                    warnings = " ".join(item.get("warnings", []))[:200]
                    snippet = f"{name}: {purpose} {warnings}".strip()
                    results.append(SearchResult(
                        title=f"FDA: {name}", url="https://open.fda.gov/",
                        snippet=snippet[:500], source="openfda"))
                return results
        except Exception as e:
            logger.debug("OpenFDA search failed: %s", e)
            return []

    async def _clinicaltrials_search(self, query: str, count: int) -> List[SearchResult]:
        """ClinicalTrials.gov v2 API -- active clinical studies (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://clinicaltrials.gov/api/v2/studies",
                                   params={"query.term": query, "pageSize": min(count, 10),
                                           "format": "json"})
                if resp.status_code != 200:
                    return []
                results = []
                for study in resp.json().get("studies", [])[:count]:
                    proto = study.get("protocolSection", {})
                    ident = proto.get("identificationModule", {})
                    title = ident.get("briefTitle", ident.get("officialTitle", ""))
                    nct = ident.get("nctId", "")
                    status = proto.get("statusModule", {}).get("overallStatus", "")
                    desc = proto.get("descriptionModule", {}).get("briefSummary", "")[:300]
                    snippet = f"{title}. Status: {status}. {desc}"
                    results.append(SearchResult(
                        title=f"Trial {nct}: {title[:80]}",
                        url=f"https://clinicaltrials.gov/study/{nct}",
                        snippet=snippet[:500], source="clinicaltrials"))
                return results
        except Exception as e:
            logger.debug("ClinicalTrials search failed: %s", e)
            return []

    async def _arxiv_search(self, query: str, count: int) -> List[SearchResult]:
        """arXiv -- physics, math, CS, biology preprints (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("http://export.arxiv.org/api/query",
                                   params={"search_query": f"all:{query}",
                                           "max_results": count, "sortBy": "relevance"})
                if resp.status_code != 200:
                    return []
                results = []
                for entry in re.finditer(r"<entry>(.*?)</entry>", resp.text, re.DOTALL):
                    block = entry.group(1)
                    title = re.search(r"<title>(.*?)</title>", block, re.DOTALL)
                    summary = re.search(r"<summary>(.*?)</summary>", block, re.DOTALL)
                    link = re.search(r'<id>(.*?)</id>', block)
                    if title and summary:
                        t = re.sub(r"\s+", " ", title.group(1)).strip()
                        s = re.sub(r"\s+", " ", summary.group(1)).strip()[:400]
                        url = link.group(1).strip() if link else ""
                        results.append(SearchResult(
                            title=t, url=url, snippet=s, source="arxiv"))
                return results[:count]
        except Exception as e:
            logger.debug("arXiv search failed: %s", e)
            return []

    async def _semantic_scholar_search(self, query: str, count: int) -> List[SearchResult]:
        """Semantic Scholar -- academic papers with citation context (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.semanticscholar.org/graph/v1/paper/search",
                                   params={"query": query, "limit": min(count, 10),
                                           "fields": "title,abstract,year,citationCount,url"})
                if resp.status_code != 200:
                    return []
                results = []
                for paper in resp.json().get("data", [])[:count]:
                    title = paper.get("title", "")
                    abstract = (paper.get("abstract") or "")[:400]
                    year = paper.get("year", "")
                    cites = paper.get("citationCount", 0)
                    snippet = f"{title} ({year}, {cites} citations). {abstract}"
                    results.append(SearchResult(
                        title=title, url=paper.get("url", ""),
                        snippet=snippet[:500], source="semantic_scholar"))
                return results
        except Exception as e:
            logger.debug("Semantic Scholar search failed: %s", e)
            return []

    async def _oeis_search(self, query: str, count: int) -> List[SearchResult]:
        """OEIS -- integer sequences for mathematical queries (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://oeis.org/search",
                                   params={"q": query, "fmt": "json"})
                if resp.status_code != 200:
                    return []
                results = []
                for seq in resp.json().get("results", [])[:count]:
                    name = seq.get("name", "")
                    number = seq.get("number", 0)
                    data = ",".join(str(x) for x in seq.get("data", [])[:15])
                    snippet = f"A{number:06d}: {name}. Sequence: {data}"
                    results.append(SearchResult(
                        title=f"OEIS A{number:06d}: {name[:60]}",
                        url=f"https://oeis.org/A{number:06d}",
                        snippet=snippet[:500], source="oeis"))
                return results
        except Exception as e:
            logger.debug("OEIS search failed: %s", e)
            return []

    async def _courtlistener_search(self, query: str, count: int) -> List[SearchResult]:
        """CourtListener -- US federal/state court opinions (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://www.courtlistener.com/api/rest/v4/search/",
                                   params={"q": query, "type": "o", "format": "json",
                                           "page_size": min(count, 10)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("results", [])[:count]:
                    case_name = item.get("caseName", "")
                    court = item.get("court", "")
                    date = item.get("dateFiled", "")
                    snippet_text = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
                    snippet = f"{case_name} ({court}, {date}). {snippet_text}"
                    results.append(SearchResult(
                        title=f"{case_name} ({date})",
                        url=f"https://www.courtlistener.com{item.get('absolute_url', '')}",
                        snippet=snippet[:500], source="courtlistener"))
                return results
        except Exception as e:
            logger.debug("CourtListener search failed: %s", e)
            return []

    async def _congress_search(self, query: str, count: int) -> List[SearchResult]:
        """Congress.gov -- US legislation, bills, laws (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.congress.gov/v3/bill",
                                   params={"query": query, "limit": min(count, 10),
                                           "format": "json"})
                if resp.status_code != 200:
                    return []
                results = []
                for bill in resp.json().get("bills", [])[:count]:
                    title = bill.get("title", "")
                    number = bill.get("number", "")
                    congress = bill.get("congress", "")
                    btype = bill.get("type", "")
                    action = bill.get("latestAction", {}).get("text", "")
                    snippet = f"{btype}{number} ({congress}th Congress): {title}. Latest: {action}"
                    results.append(SearchResult(
                        title=f"{btype}{number}: {title[:80]}",
                        url=bill.get("url", f"https://congress.gov/bill/{congress}th-congress/{btype.lower()}/{number}"),
                        snippet=snippet[:500], source="congress"))
                return results
        except Exception as e:
            logger.debug("Congress.gov search failed: %s", e)
            return []

    async def _fred_search(self, query: str, count: int) -> List[SearchResult]:
        """FRED -- Federal Reserve economic data series (free, no key for search)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.stlouisfed.org/fred/series/search",
                                   params={"search_text": query, "limit": min(count, 10),
                                           "file_type": "json",
                                           "api_key": os.environ.get("FRED_API_KEY", "")})
                if resp.status_code != 200:
                    return []
                results = []
                for series in resp.json().get("seriess", [])[:count]:
                    sid = series.get("id", "")
                    title = series.get("title", "")
                    freq = series.get("frequency", "")
                    notes = (series.get("notes") or "")[:200]
                    snippet = f"{title} ({freq}). {notes}"
                    results.append(SearchResult(
                        title=f"FRED {sid}: {title[:80]}",
                        url=f"https://fred.stlouisfed.org/series/{sid}",
                        snippet=snippet[:500], source="fred"))
                return results
        except Exception as e:
            logger.debug("FRED search failed: %s", e)
            return []

    async def _world_bank_search(self, query: str, count: int) -> List[SearchResult]:
        """World Bank -- global development indicators (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.worldbank.org/v2/indicator",
                                   params={"format": "json", "per_page": min(count, 10),
                                           "source": "2"})
                if resp.status_code != 200:
                    return []
                results = []
                data = resp.json()
                indicators = data[1] if isinstance(data, list) and len(data) > 1 else []
                q_lower = query.lower()
                matched = [ind for ind in indicators
                           if any(w in (ind.get("name", "") + ind.get("sourceNote", "")).lower()
                                  for w in q_lower.split() if len(w) > 3)]
                for ind in matched[:count]:
                    name = ind.get("name", "")
                    note = (ind.get("sourceNote") or "")[:300]
                    iid = ind.get("id", "")
                    snippet = f"{name}. {note}"
                    results.append(SearchResult(
                        title=f"World Bank: {name[:80]}",
                        url=f"https://data.worldbank.org/indicator/{iid}",
                        snippet=snippet[:500], source="world_bank"))
                return results
        except Exception as e:
            logger.debug("World Bank search failed: %s", e)
            return []

    async def _geonames_search(self, query: str, count: int) -> List[SearchResult]:
        """GeoNames -- geographic data, places, features (free with username)."""
        try:
            username = os.environ.get("GEONAMES_USER", "demo")
            async with await self._src_client() as c:
                resp = await c.get("http://api.geonames.org/searchJSON",
                                   params={"q": query, "maxRows": min(count, 10),
                                           "username": username, "style": "FULL"})
                if resp.status_code != 200:
                    return []
                results = []
                for geo in resp.json().get("geonames", [])[:count]:
                    name = geo.get("name", "")
                    country = geo.get("countryName", "")
                    pop = geo.get("population", 0)
                    feature = geo.get("fclName", "")
                    lat = geo.get("lat", "")
                    lng = geo.get("lng", "")
                    snippet = f"{name}, {country}. Type: {feature}. Population: {pop:,}. Coords: {lat}, {lng}."
                    results.append(SearchResult(
                        title=f"{name}, {country}",
                        url=f"https://www.geonames.org/{geo.get('geonameId', '')}",
                        snippet=snippet[:500], source="geonames"))
                return results
        except Exception as e:
            logger.debug("GeoNames search failed: %s", e)
            return []

    async def _wikidata_search(self, query: str, count: int) -> List[SearchResult]:
        """Wikidata -- structured knowledge graph (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://www.wikidata.org/w/api.php",
                                   params={"action": "wbsearchentities", "search": query,
                                           "language": "en", "limit": min(count, 10),
                                           "format": "json"})
                if resp.status_code != 200:
                    return []
                results = []
                for entity in resp.json().get("search", [])[:count]:
                    label = entity.get("label", "")
                    desc = entity.get("description", "")
                    qid = entity.get("id", "")
                    snippet = f"{label}: {desc}"
                    results.append(SearchResult(
                        title=f"Wikidata {qid}: {label}",
                        url=f"https://www.wikidata.org/wiki/{qid}",
                        snippet=snippet[:500], source="wikidata"))
                return results
        except Exception as e:
            logger.debug("Wikidata search failed: %s", e)
            return []

    async def _stackexchange_search(self, query: str, count: int) -> List[SearchResult]:
        """Stack Exchange -- Q&A across 170+ sites (free, no key for basic)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.stackexchange.com/2.3/search/excerpts",
                                   params={"q": query, "pagesize": min(count, 10),
                                           "order": "desc", "sort": "relevance",
                                           "site": "stackoverflow"})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("items", [])[:count]:
                    title = re.sub(r"<[^>]+>", "", item.get("title", ""))
                    body = re.sub(r"<[^>]+>", "", item.get("excerpt", ""))[:300]
                    snippet = f"{title}. {body}"
                    results.append(SearchResult(
                        title=title,
                        url=f"https://stackoverflow.com/q/{item.get('question_id', '')}",
                        snippet=snippet[:500], source="stackexchange"))
                return results
        except Exception as e:
            logger.debug("StackExchange search failed: %s", e)
            return []

    async def _sec_edgar_search(self, query: str, count: int) -> List[SearchResult]:
        """SEC EDGAR -- company filings, 10-K, 10-Q (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://efts.sec.gov/LATEST/search-index",
                                   params={"q": query, "dateRange": "custom",
                                           "startdt": "2024-01-01", "forms": "10-K,10-Q,8-K"})
                if resp.status_code != 200:
                    return []
                results = []
                for hit in resp.json().get("hits", {}).get("hits", [])[:count]:
                    src = hit.get("_source", {})
                    name = src.get("entity_name", "")
                    form = src.get("form_type", "")
                    date = src.get("file_date", "")
                    snippet = f"{name} filed {form} on {date}."
                    results.append(SearchResult(
                        title=f"SEC {form}: {name}",
                        url=f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company={name}",
                        snippet=snippet[:500], source="sec_edgar"))
                return results
        except Exception as e:
            logger.debug("SEC EDGAR search failed: %s", e)
            return []

    async def _newsapi_search(self, query: str, count: int) -> List[SearchResult]:
        """NewsAPI.org -- current news articles (requires API key)."""
        if not NEWS_API_KEY:
            return []
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://newsapi.org/v2/everything",
                                   params={"q": query, "pageSize": min(count, 10),
                                           "sortBy": "relevancy", "language": "en",
                                           "apiKey": NEWS_API_KEY})
                if resp.status_code != 200:
                    return []
                results = []
                for article in resp.json().get("articles", [])[:count]:
                    title = article.get("title", "")
                    desc = article.get("description", "") or ""
                    source_name = article.get("source", {}).get("name", "")
                    pub = article.get("publishedAt", "")[:10]
                    snippet = f"[{source_name}, {pub}] {title}. {desc}"
                    results.append(SearchResult(
                        title=title, url=article.get("url", ""),
                        snippet=snippet[:500], source="newsapi"))
                return results
        except Exception as e:
            logger.debug("NewsAPI search failed: %s", e)
            return []

    async def _open_library_search(self, query: str, count: int) -> List[SearchResult]:
        """Open Library -- books and literary works (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://openlibrary.org/search.json",
                                   params={"q": query, "limit": min(count, 10)})
                if resp.status_code != 200:
                    return []
                results = []
                for doc in resp.json().get("docs", [])[:count]:
                    title = doc.get("title", "")
                    authors = ", ".join(doc.get("author_name", [])[:3])
                    year = doc.get("first_publish_year", "")
                    subjects = ", ".join(doc.get("subject", [])[:5])
                    snippet = f"{title} by {authors} ({year}). Subjects: {subjects}"
                    key = doc.get("key", "")
                    results.append(SearchResult(
                        title=f"{title} ({year})",
                        url=f"https://openlibrary.org{key}",
                        snippet=snippet[:500], source="open_library"))
                return results
        except Exception as e:
            logger.debug("Open Library search failed: %s", e)
            return []

    async def _github_search(self, query: str, count: int) -> List[SearchResult]:
        """GitHub -- repository and code search (free, rate-limited)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(
                    "https://api.github.com/search/repositories",
                    params={"q": query, "per_page": min(count, 10),
                            "sort": "stars", "order": "desc"},
                    headers={"Accept": "application/vnd.github+json"},
                )
                if resp.status_code != 200:
                    return []
                results = []
                for repo in resp.json().get("items", [])[:count]:
                    name = repo.get("full_name", "")
                    desc = repo.get("description", "") or ""
                    stars = repo.get("stargazers_count", 0)
                    lang = repo.get("language", "") or ""
                    snippet = f"{name} ({lang}, {stars:,}★). {desc}"
                    results.append(SearchResult(
                        title=name,
                        url=repo.get("html_url", ""),
                        snippet=snippet[:500], source="github"))
                return results
        except Exception as e:
            logger.debug("GitHub search failed: %s", e)
            return []

    async def _nominatim_search(self, query: str, count: int) -> List[SearchResult]:
        """OpenStreetMap Nominatim -- geocoding and place lookup (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(
                    "https://nominatim.openstreetmap.org/search",
                    params={"q": query, "format": "json",
                            "limit": min(count, 10), "addressdetails": "1"},
                )
                if resp.status_code != 200:
                    return []
                results = []
                for place in resp.json()[:count]:
                    name = place.get("display_name", "")
                    ptype = place.get("type", "")
                    lat = place.get("lat", "")
                    lon = place.get("lon", "")
                    snippet = f"{name}. Type: {ptype}. Coords: {lat}, {lon}."
                    osm_id = place.get("osm_id", "")
                    results.append(SearchResult(
                        title=name[:120],
                        url=f"https://www.openstreetmap.org/{place.get('osm_type', 'node')}/{osm_id}",
                        snippet=snippet[:500], source="nominatim"))
                return results
        except Exception as e:
            logger.debug("Nominatim search failed: %s", e)
            return []

    async def _gdelt_search(self, query: str, count: int) -> List[SearchResult]:
        """GDELT -- global event/news monitoring (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc",
                    params={"query": query, "mode": "artlist",
                            "format": "json", "maxrecords": min(count, 10)},
                )
                if resp.status_code != 200:
                    return []
                results = []
                for article in resp.json().get("articles", [])[:count]:
                    title = article.get("title", "")
                    url = article.get("url", "")
                    source_name = article.get("domain", "")
                    date = article.get("seendate", "")[:10]
                    lang = article.get("language", "")
                    snippet = f"[{source_name}, {date}] {title}. Language: {lang}"
                    results.append(SearchResult(
                        title=title[:120], url=url,
                        snippet=snippet[:500], source="gdelt"))
                return results
        except Exception as e:
            logger.debug("GDELT search failed: %s", e)
            return []

    async def _wikinews_search(self, query: str, count: int) -> List[SearchResult]:
        """Wikinews -- free-content news (free, no key)."""
        try:
            wiki_ua = "PRISM-NRS/2.0 (https://velariq.ai; team@velariq.ai)"
            async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT,
                                         headers={"User-Agent": wiki_ua}) as wc:
                resp = await wc.get("https://en.wikinews.org/w/api.php", params={
                    "action": "query", "list": "search",
                    "srsearch": query, "format": "json",
                    "srlimit": min(count, 10), "utf8": "1",
                })
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("query", {}).get("search", [])[:count]:
                    title = item.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", item.get("snippet", "")).strip()
                    url = f"https://en.wikinews.org/wiki/{title.replace(' ', '_')}"
                    if title:
                        results.append(SearchResult(
                            title=title, url=url,
                            snippet=snippet[:500], source="wikinews"))
                return results
        except Exception as e:
            logger.debug("Wikinews search failed: %s", e)
            return []

    # ── Government / Official Data Sources ────────────────────────────────

    async def _data_gov_search(self, query: str, count: int) -> List[SearchResult]:
        """US Government open data catalog (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://catalog.data.gov/api/3/action/package_search",
                                   params={"q": query, "rows": min(count, 10)})
                if resp.status_code != 200:
                    return []
                results = []
                for pkg in resp.json().get("result", {}).get("results", [])[:count]:
                    title = pkg.get("title", "")
                    notes = pkg.get("notes", "")[:400]
                    org = pkg.get("organization", {}).get("title", "")
                    url = f"https://catalog.data.gov/dataset/{pkg.get('name', '')}"
                    results.append(SearchResult(
                        title=title, url=url,
                        snippet=f"{notes} (Publisher: {org})", source="data_gov"))
                return results
        except Exception as e:
            logger.debug("data.gov search failed: %s", e)
            return []

    async def _eu_open_data_search(self, query: str, count: int) -> List[SearchResult]:
        """EU Open Data Portal (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://data.europa.eu/api/hub/search/datasets",
                                   params={"q": query, "limit": min(count, 10)})
                if resp.status_code != 200:
                    return []
                results = []
                for ds in resp.json().get("result", {}).get("results", [])[:count]:
                    title = ds.get("title", {})
                    t = title.get("en", next(iter(title.values()), "")) if isinstance(title, dict) else str(title)
                    desc = ds.get("description", {})
                    d = desc.get("en", next(iter(desc.values()), ""))[:400] if isinstance(desc, dict) else str(desc)[:400]
                    results.append(SearchResult(
                        title=t, url=ds.get("id", ""),
                        snippet=d, source="eu_open_data"))
                return results
        except Exception as e:
            logger.debug("EU Open Data search failed: %s", e)
            return []

    async def _oecd_search(self, query: str, count: int) -> List[SearchResult]:
        """OECD data catalog search (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://sdmx.oecd.org/public/rest/dataflow/OECD",
                                   headers={"Accept": "application/json"})
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for flow in resp.json().get("data", {}).get("dataflows", []):
                    name = flow.get("name", "")
                    desc = flow.get("description", "")
                    text = f"{name} {desc}".lower()
                    if any(w in text for w in q_lower.split()):
                        results.append(SearchResult(
                            title=name, url=f"https://data.oecd.org",
                            snippet=desc[:400], source="oecd"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("OECD search failed: %s", e)
            return []

    async def _imf_search(self, query: str, count: int) -> List[SearchResult]:
        """IMF data API (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://www.imf.org/external/datamapper/api/v1/indicators")
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for k, v in resp.json().get("indicators", {}).items():
                    label = v.get("label", "")
                    if any(w in label.lower() for w in q_lower.split() if len(w) > 2):
                        results.append(SearchResult(
                            title=label, url=f"https://www.imf.org/external/datamapper/{k}",
                            snippet=f"IMF indicator: {label} ({k})", source="imf"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("IMF search failed: %s", e)
            return []

    async def _who_gho_search(self, query: str, count: int) -> List[SearchResult]:
        """WHO Global Health Observatory (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://ghoapi.azureedge.net/api/Indicator",
                                   params={"$filter": f"contains(IndicatorName,'{query}')"})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("value", [])[:count]:
                    code = item.get("IndicatorCode", "")
                    name = item.get("IndicatorName", "")
                    results.append(SearchResult(
                        title=name, url=f"https://www.who.int/data/gho/data/indicators/indicator-details/GHO/{code}",
                        snippet=f"WHO GHO: {name}", source="who_gho"))
                return results
        except Exception as e:
            logger.debug("WHO GHO search failed: %s", e)
            return []

    async def _noaa_search(self, query: str, count: int) -> List[SearchResult]:
        """NOAA Climate Data (key optional via NOAA_TOKEN env)."""
        try:
            token = os.environ.get("NOAA_TOKEN", "")
            headers = {"token": token} if token else {}
            async with await self._src_client() as c:
                resp = await c.get("https://www.ncei.noaa.gov/cdo-web/api/v2/datasets",
                                   headers=headers)
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for ds in resp.json().get("results", []):
                    name = ds.get("name", "")
                    if any(w in name.lower() for w in q_lower.split() if len(w) > 2) or len(results) < 2:
                        results.append(SearchResult(
                            title=name, url=f"https://www.ncei.noaa.gov/cdo-web/datasets/{ds.get('id', '')}",
                            snippet=f"NOAA: {name}. Coverage: {ds.get('mindate', '')} to {ds.get('maxdate', '')}",
                            source="noaa"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("NOAA search failed: %s", e)
            return []

    async def _usgs_search(self, query: str, count: int) -> List[SearchResult]:
        """USGS Earthquake Catalog (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://earthquake.usgs.gov/fdsnws/event/1/query",
                                   params={"format": "geojson", "limit": min(count, 20),
                                           "orderby": "time"})
                if resp.status_code != 200:
                    return []
                results = []
                for feat in resp.json().get("features", [])[:count]:
                    props = feat.get("properties", {})
                    title = props.get("title", props.get("place", ""))
                    mag = props.get("mag", "?")
                    url = props.get("url", "https://earthquake.usgs.gov")
                    results.append(SearchResult(
                        title=title, url=url,
                        snippet=f"Magnitude {mag}. {props.get('type', '')}. Status: {props.get('status', '')}",
                        source="usgs"))
                return results
        except Exception as e:
            logger.debug("USGS search failed: %s", e)
            return []

    async def _nasa_search(self, query: str, count: int) -> List[SearchResult]:
        """NASA Image and Video Library (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://images-api.nasa.gov/search",
                                   params={"q": query, "media_type": "image",
                                           "page_size": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("collection", {}).get("items", [])[:count]:
                    data = item.get("data", [{}])[0] if item.get("data") else {}
                    title = data.get("title", "")
                    desc = data.get("description", "")[:400]
                    nasa_id = data.get("nasa_id", "")
                    results.append(SearchResult(
                        title=title, url=f"https://images.nasa.gov/details/{nasa_id}",
                        snippet=desc, source="nasa"))
                return results
        except Exception as e:
            logger.debug("NASA search failed: %s", e)
            return []

    async def _uk_parliament_search(self, query: str, count: int) -> List[SearchResult]:
        """UK Parliament Members API (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://members-api.parliament.uk/api/Members/Search",
                                   params={"Name": query, "take": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("items", [])[:count]:
                    val = item.get("value", {})
                    name = val.get("nameDisplayAs", "")
                    party = val.get("latestParty", {}).get("name", "")
                    house = val.get("latestHouseMembership", {}).get("membershipFrom", "")
                    mid = val.get("id", "")
                    results.append(SearchResult(
                        title=name, url=f"https://members.parliament.uk/member/{mid}",
                        snippet=f"{name} — {party}, {house}",
                        source="uk_parliament"))
                return results
        except Exception as e:
            logger.debug("UK Parliament search failed: %s", e)
            return []

    async def _eurlex_search(self, query: str, count: int) -> List[SearchResult]:
        """EUR-Lex EU law search (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://eur-lex.europa.eu/EURLexWebService",
                                   params={"text": query, "page": 1,
                                           "pageSize": min(count, 10), "type": "legislation"})
                if resp.status_code != 200:
                    resp = await c.get("https://eur-lex.europa.eu/search.html",
                                       params={"text": query, "type": "quick"})
                    if resp.status_code == 200:
                        return [SearchResult(
                            title=f"EUR-Lex: {query}",
                            url=f"https://eur-lex.europa.eu/search.html?text={query}",
                            snippet=f"EU legislation search for: {query}",
                            source="eurlex")]
                    return []
                results = []
                for doc in resp.json().get("results", [])[:count]:
                    results.append(SearchResult(
                        title=doc.get("title", ""), url=doc.get("url", ""),
                        snippet=doc.get("excerpt", "")[:400], source="eurlex"))
                return results
        except Exception as e:
            logger.debug("EUR-Lex search failed: %s", e)
            return []

    async def _federal_register_search(self, query: str, count: int) -> List[SearchResult]:
        """US Federal Register (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://www.federalregister.gov/api/v1/documents.json",
                                   params={"conditions[term]": query,
                                           "per_page": min(count, 20), "order": "relevance"})
                if resp.status_code != 200:
                    return []
                results = []
                for doc in resp.json().get("results", [])[:count]:
                    title = doc.get("title", "")
                    abstract = doc.get("abstract", "") or ""
                    results.append(SearchResult(
                        title=title, url=doc.get("html_url", ""),
                        snippet=f"{abstract[:300]} (Type: {doc.get('type', '')})",
                        source="federal_register"))
                return results
        except Exception as e:
            logger.debug("Federal Register search failed: %s", e)
            return []

    async def _epa_search(self, query: str, count: int) -> List[SearchResult]:
        """EPA ECHO environmental compliance (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://echo.epa.gov/tools/web-services/facility-search-all",
                                   params={"p_fn": query, "output": "JSON",
                                           "p_act": "Y"})
                if resp.status_code != 200:
                    return []
                results = []
                for fac in resp.json().get("Results", {}).get("Facilities", [])[:count]:
                    name = fac.get("FacName", "")
                    addr = fac.get("FacStreet", "")
                    city = fac.get("FacCity", "")
                    state = fac.get("FacState", "")
                    results.append(SearchResult(
                        title=name, url=f"https://echo.epa.gov/detailed-facility-report?fid={fac.get('RegistryId', '')}",
                        snippet=f"{name}, {addr}, {city}, {state}",
                        source="epa"))
                return results
        except Exception as e:
            logger.debug("EPA search failed: %s", e)
            return []

    async def _bls_search(self, query: str, count: int) -> List[SearchResult]:
        """Bureau of Labor Statistics (free, key optional via BLS_API_KEY)."""
        try:
            key = os.environ.get("BLS_API_KEY", "")
            async with await self._src_client() as c:
                resp = await c.get("https://api.bls.gov/publicAPI/v2/timeseries/popular",
                                   params={"survey": query[:2].upper()} if key else {})
                if resp.status_code != 200:
                    return [SearchResult(
                        title=f"BLS: {query}",
                        url=f"https://data.bls.gov/cgi-bin/dsrv?{query[:2].lower()}",
                        snippet=f"Bureau of Labor Statistics data for: {query}",
                        source="bls")]
                results = []
                for series in resp.json().get("Results", {}).get("series", [])[:count]:
                    sid = series.get("seriesID", "")
                    results.append(SearchResult(
                        title=f"BLS Series {sid}",
                        url=f"https://data.bls.gov/timeseries/{sid}",
                        snippet=f"Time series {sid}", source="bls"))
                return results
        except Exception as e:
            logger.debug("BLS search failed: %s", e)
            return []

    async def _census_search(self, query: str, count: int) -> List[SearchResult]:
        """US Census Bureau data discovery (free, key optional via CENSUS_API_KEY)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.census.gov/data.json")
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for ds in resp.json().get("dataset", []):
                    title = ds.get("title", "")
                    desc = ds.get("description", "")
                    if any(w in f"{title} {desc}".lower() for w in q_lower.split() if len(w) > 2):
                        results.append(SearchResult(
                            title=title,
                            url=ds.get("distribution", [{}])[0].get("accessURL", "https://data.census.gov") if ds.get("distribution") else "https://data.census.gov",
                            snippet=desc[:400], source="census"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("Census search failed: %s", e)
            return []

    async def _fao_search(self, query: str, count: int) -> List[SearchResult]:
        """FAO food and agriculture statistics (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://fenixservices.fao.org/faostat/api/v1/en/definitions/domain")
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for item in resp.json().get("data", []):
                    label = item.get("label", "")
                    code = item.get("code", "")
                    if any(w in label.lower() for w in q_lower.split() if len(w) > 2):
                        results.append(SearchResult(
                            title=label,
                            url=f"https://www.fao.org/faostat/en/#data/{code}",
                            snippet=f"FAO domain: {label} ({code})", source="fao"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("FAO search failed: %s", e)
            return []

    async def _eurostat_search(self, query: str, count: int) -> List[SearchResult]:
        """Eurostat European statistics (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://ec.europa.eu/eurostat/api/dissemination/catalogue/toc/txt",
                                   params={"lang": "en"})
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for line in resp.text.split("\n"):
                    if any(w in line.lower() for w in q_lower.split() if len(w) > 3):
                        parts = line.strip().split("\t")
                        if len(parts) >= 2:
                            code, title = parts[0], parts[1]
                            results.append(SearchResult(
                                title=title, url=f"https://ec.europa.eu/eurostat/databrowser/view/{code}/default/table",
                                snippet=f"Eurostat: {title}", source="eurostat"))
                            if len(results) >= count:
                                break
                return results
        except Exception as e:
            logger.debug("Eurostat search failed: %s", e)
            return []

    async def _uspto_search(self, query: str, count: int) -> List[SearchResult]:
        """USPTO Patent search (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://developer.uspto.gov/ds-api/oa_citations/v2/records",
                                   params={"criteria": f'*:*&q="{query}"',
                                           "start": 0, "rows": min(count, 20)})
                if resp.status_code != 200:
                    return [SearchResult(
                        title=f"USPTO: {query}",
                        url=f"https://patft.uspto.gov/netacgi/nph-Parser?Term1={query.replace(' ', '+')}&Sect1=PTO2&TERM1={query.replace(' ', '+')}",
                        snippet=f"US Patent search for: {query}",
                        source="uspto")]
                results = []
                for doc in resp.json().get("response", {}).get("docs", [])[:count]:
                    title = doc.get("patent_title", doc.get("title", ""))
                    pat_num = doc.get("patent_number", "")
                    results.append(SearchResult(
                        title=title, url=f"https://patents.google.com/patent/US{pat_num}",
                        snippet=f"US Patent {pat_num}: {title}",
                        source="uspto"))
                return results
        except Exception as e:
            logger.debug("USPTO search failed: %s", e)
            return []

    async def _eia_search(self, query: str, count: int) -> List[SearchResult]:
        """US Energy Information Administration (key optional via EIA_API_KEY)."""
        try:
            key = os.environ.get("EIA_API_KEY", "")
            async with await self._src_client() as c:
                params: Dict[str, Any] = {"search[value]": query, "search[search_field]": "name"}
                if key:
                    params["api_key"] = key
                resp = await c.get("https://api.eia.gov/v2/", params=params)
                if resp.status_code != 200:
                    return [SearchResult(
                        title=f"EIA: {query}",
                        url=f"https://www.eia.gov/opendata/browser/?search={query}",
                        snippet=f"US Energy data for: {query}",
                        source="eia")]
                results = []
                for route in resp.json().get("response", {}).get("routes", [])[:count]:
                    results.append(SearchResult(
                        title=route.get("name", ""), url=f"https://www.eia.gov/opendata/browser/{route.get('id', '')}",
                        snippet=route.get("description", "")[:400], source="eia"))
                return results
        except Exception as e:
            logger.debug("EIA search failed: %s", e)
            return []

    # ── Academic / Scientific Sources ──────────────────────────────────────

    async def _crossref_search(self, query: str, count: int) -> List[SearchResult]:
        """CrossRef DOI metadata (free, no key, polite pool with mailto)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.crossref.org/works",
                                   params={"query": query, "rows": min(count, 20),
                                           "mailto": "team@velariq.ai"})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("message", {}).get("items", [])[:count]:
                    titles = item.get("title", [])
                    title = titles[0] if titles else ""
                    doi = item.get("DOI", "")
                    container = item.get("container-title", [])
                    journal = container[0] if container else ""
                    year = ""
                    pub = item.get("published-print") or item.get("published-online") or {}
                    parts = pub.get("date-parts", [[]])
                    if parts and parts[0]:
                        year = str(parts[0][0])
                    snippet = f"{title}. {journal} ({year})."
                    authors = item.get("author", [])
                    if authors:
                        snippet += f" {authors[0].get('family', '')} et al."
                    results.append(SearchResult(
                        title=title, url=f"https://doi.org/{doi}",
                        snippet=snippet[:500], source="crossref"))
                return results
        except Exception as e:
            logger.debug("CrossRef search failed: %s", e)
            return []

    async def _dblp_search(self, query: str, count: int) -> List[SearchResult]:
        """DBLP computer science bibliography (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://dblp.org/search/publ/api",
                                   params={"q": query, "format": "json",
                                           "h": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                hits = resp.json().get("result", {}).get("hits", {}).get("hit", [])
                for hit in hits[:count]:
                    info = hit.get("info", {})
                    title = info.get("title", "")
                    venue = info.get("venue", "")
                    year = info.get("year", "")
                    url = info.get("ee", info.get("url", ""))
                    authors = info.get("authors", {}).get("author", [])
                    if isinstance(authors, dict):
                        authors = [authors]
                    author_str = ", ".join(a.get("text", "") if isinstance(a, dict) else str(a) for a in authors[:3])
                    results.append(SearchResult(
                        title=title, url=url,
                        snippet=f"{title}. {venue} ({year}). {author_str}",
                        source="dblp"))
                return results
        except Exception as e:
            logger.debug("DBLP search failed: %s", e)
            return []

    async def _biorxiv_search(self, query: str, count: int) -> List[SearchResult]:
        """bioRxiv preprints (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(f"https://api.biorxiv.org/details/biorxiv/2024-01-01/2026-12-31/0/{min(count, 30)}")
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for paper in resp.json().get("collection", []):
                    title = paper.get("title", "")
                    abstract = paper.get("abstract", "")
                    if any(w in f"{title} {abstract}".lower() for w in q_lower.split() if len(w) > 3):
                        doi = paper.get("doi", "")
                        results.append(SearchResult(
                            title=title, url=f"https://doi.org/{doi}",
                            snippet=f"{abstract[:300]} ({paper.get('date', '')})",
                            source="biorxiv"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("bioRxiv search failed: %s", e)
            return []

    async def _medrxiv_search(self, query: str, count: int) -> List[SearchResult]:
        """medRxiv preprints (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(f"https://api.biorxiv.org/details/medrxiv/2024-01-01/2026-12-31/0/{min(count, 30)}")
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for paper in resp.json().get("collection", []):
                    title = paper.get("title", "")
                    abstract = paper.get("abstract", "")
                    if any(w in f"{title} {abstract}".lower() for w in q_lower.split() if len(w) > 3):
                        doi = paper.get("doi", "")
                        results.append(SearchResult(
                            title=title, url=f"https://doi.org/{doi}",
                            snippet=f"{abstract[:300]} ({paper.get('date', '')})",
                            source="medrxiv"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("medRxiv search failed: %s", e)
            return []

    async def _chebi_search(self, query: str, count: int) -> List[SearchResult]:
        """ChEBI chemical entities (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://www.ebi.ac.uk/chebi/advancedSearchFT.do",
                                   params={"searchString": query, "queryBean.maximumResults": min(count, 20),
                                           "queryBean.stars": 3})
                if resp.status_code != 200:
                    return []
                results = []
                for line in resp.text.split("CHEBI:"):
                    if len(results) >= count:
                        break
                    chebi_id = line[:10].split('"')[0].split("<")[0].strip()
                    if chebi_id.isdigit():
                        results.append(SearchResult(
                            title=f"ChEBI:{chebi_id}", url=f"https://www.ebi.ac.uk/chebi/searchId.do?chebiId=CHEBI:{chebi_id}",
                            snippet=f"Chemical entity CHEBI:{chebi_id}", source="chebi"))
                return results
        except Exception as e:
            logger.debug("ChEBI search failed: %s", e)
            return []

    async def _uniprot_search(self, query: str, count: int) -> List[SearchResult]:
        """UniProt protein database (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://rest.uniprot.org/uniprotkb/search",
                                   params={"query": query, "size": min(count, 25),
                                           "format": "json"})
                if resp.status_code != 200:
                    return []
                results = []
                for entry in resp.json().get("results", [])[:count]:
                    acc = entry.get("primaryAccession", "")
                    protein = entry.get("proteinDescription", {})
                    rec = protein.get("recommendedName", {})
                    name = rec.get("fullName", {}).get("value", "") if rec else ""
                    org = entry.get("organism", {}).get("scientificName", "")
                    results.append(SearchResult(
                        title=f"{name} ({acc})", url=f"https://www.uniprot.org/uniprot/{acc}",
                        snippet=f"Protein: {name}. Organism: {org}. Accession: {acc}",
                        source="uniprot"))
                return results
        except Exception as e:
            logger.debug("UniProt search failed: %s", e)
            return []

    async def _genbank_search(self, query: str, count: int) -> List[SearchResult]:
        """NCBI GenBank nucleotide (free, no key)."""
        try:
            async with await self._src_client() as c:
                sr = await c.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                                 params={"db": "nucleotide", "term": query, "retmax": min(count, 10),
                                         "retmode": "json", "sort": "relevance"})
                if sr.status_code != 200:
                    return []
                ids = sr.json().get("esearchresult", {}).get("idlist", [])
                if not ids:
                    return []
                detail = await c.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                                     params={"db": "nucleotide", "id": ",".join(ids), "retmode": "json"})
                if detail.status_code != 200:
                    return []
                results = []
                for uid in ids[:count]:
                    doc = detail.json().get("result", {}).get(uid, {})
                    title = doc.get("title", "")
                    acc = doc.get("accessionversion", uid)
                    results.append(SearchResult(
                        title=title, url=f"https://www.ncbi.nlm.nih.gov/nuccore/{acc}",
                        snippet=f"{title}. Organism: {doc.get('organism', '')}. Length: {doc.get('slen', '')} bp",
                        source="genbank"))
                return results
        except Exception as e:
            logger.debug("GenBank search failed: %s", e)
            return []

    async def _kegg_search(self, query: str, count: int) -> List[SearchResult]:
        """KEGG biological pathways (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(f"https://rest.kegg.jp/find/pathway/{query}")
                if resp.status_code != 200:
                    return []
                results = []
                for line in resp.text.strip().split("\n")[:count]:
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        pathway_id = parts[0].strip()
                        name = parts[1].strip()
                        results.append(SearchResult(
                            title=name, url=f"https://www.genome.jp/entry/{pathway_id}",
                            snippet=f"KEGG pathway {pathway_id}: {name}",
                            source="kegg"))
                return results
        except Exception as e:
            logger.debug("KEGG search failed: %s", e)
            return []

    async def _ads_nasa_search(self, query: str, count: int) -> List[SearchResult]:
        """NASA ADS astrophysics (key optional via ADS_DEV_KEY)."""
        try:
            key = os.environ.get("ADS_DEV_KEY", "")
            if not key:
                return []
            async with await self._src_client() as c:
                resp = await c.get("https://api.adsabs.harvard.edu/v1/search/query",
                                   params={"q": query, "rows": min(count, 20), "fl": "title,bibcode,abstract,author,year"},
                                   headers={"Authorization": f"Bearer {key}"})
                if resp.status_code != 200:
                    return []
                results = []
                for doc in resp.json().get("response", {}).get("docs", [])[:count]:
                    title = doc.get("title", [""])[0] if doc.get("title") else ""
                    bib = doc.get("bibcode", "")
                    abstract = (doc.get("abstract", "") or "")[:300]
                    year = doc.get("year", "")
                    results.append(SearchResult(
                        title=title, url=f"https://ui.adsabs.harvard.edu/abs/{bib}",
                        snippet=f"{abstract} ({year})", source="ads_nasa"))
                return results
        except Exception as e:
            logger.debug("ADS search failed: %s", e)
            return []

    async def _inspire_hep_search(self, query: str, count: int) -> List[SearchResult]:
        """INSPIRE-HEP particle physics (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://inspirehep.net/api/literature",
                                   params={"q": query, "size": min(count, 25),
                                           "fields": "titles,abstracts,dois,authors"})
                if resp.status_code != 200:
                    return []
                results = []
                for hit in resp.json().get("hits", {}).get("hits", [])[:count]:
                    meta = hit.get("metadata", {})
                    titles = meta.get("titles", [{}])
                    title = titles[0].get("title", "") if titles else ""
                    abstracts = meta.get("abstracts", [{}])
                    abstract = abstracts[0].get("value", "")[:300] if abstracts else ""
                    rec_id = hit.get("id", "")
                    results.append(SearchResult(
                        title=title, url=f"https://inspirehep.net/literature/{rec_id}",
                        snippet=abstract, source="inspire_hep"))
                return results
        except Exception as e:
            logger.debug("INSPIRE-HEP search failed: %s", e)
            return []

    async def _zbmath_search(self, query: str, count: int) -> List[SearchResult]:
        """zbMATH Open mathematics (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.zbmath.org/v1/document/_search",
                                   params={"search_string": query, "page_size": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("result", [])[:count]:
                    title = item.get("title", "")
                    zbl = item.get("id", "")
                    results.append(SearchResult(
                        title=title, url=f"https://zbmath.org/?q=an:{zbl}",
                        snippet=f"zbMATH: {title}. Year: {item.get('year', '')}",
                        source="zbmath"))
                return results
        except Exception as e:
            logger.debug("zbMATH search failed: %s", e)
            return []

    async def _springer_search(self, query: str, count: int) -> List[SearchResult]:
        """Springer Nature metadata (key optional via SPRINGER_API_KEY)."""
        try:
            key = os.environ.get("SPRINGER_API_KEY", "")
            if not key:
                return []
            async with await self._src_client() as c:
                resp = await c.get("https://api.springernature.com/meta/v2/json",
                                   params={"q": query, "s": 1, "p": min(count, 20),
                                           "api_key": key})
                if resp.status_code != 200:
                    return []
                results = []
                for rec in resp.json().get("records", [])[:count]:
                    title = rec.get("title", "")
                    doi = rec.get("doi", "")
                    abstract = rec.get("abstract", "")[:300]
                    results.append(SearchResult(
                        title=title, url=f"https://doi.org/{doi}" if doi else rec.get("url", [{}])[0].get("value", ""),
                        snippet=abstract, source="springer"))
                return results
        except Exception as e:
            logger.debug("Springer search failed: %s", e)
            return []

    async def _plos_search(self, query: str, count: int) -> List[SearchResult]:
        """PLOS open access journals (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.plos.org/search",
                                   params={"q": query, "rows": min(count, 20), "wt": "json",
                                           "fl": "id,title_display,abstract,journal,publication_date"})
                if resp.status_code != 200:
                    return []
                results = []
                for doc in resp.json().get("response", {}).get("docs", [])[:count]:
                    title = doc.get("title_display", "")
                    abstract = (doc.get("abstract", [""])[0] if doc.get("abstract") else "")[:300]
                    doi = doc.get("id", "")
                    results.append(SearchResult(
                        title=title, url=f"https://doi.org/{doi}",
                        snippet=f"{abstract}. {doc.get('journal', '')}",
                        source="plos"))
                return results
        except Exception as e:
            logger.debug("PLOS search failed: %s", e)
            return []

    async def _doaj_search(self, query: str, count: int) -> List[SearchResult]:
        """Directory of Open Access Journals (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(f"https://doaj.org/api/search/articles/{query}",
                                   params={"pageSize": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("results", [])[:count]:
                    bibjson = item.get("bibjson", {})
                    title = bibjson.get("title", "")
                    abstract = bibjson.get("abstract", "")[:300]
                    journal = bibjson.get("journal", {}).get("title", "")
                    links = bibjson.get("link", [])
                    url = links[0].get("url", "") if links else ""
                    results.append(SearchResult(
                        title=title, url=url,
                        snippet=f"{abstract}. {journal}", source="doaj"))
                return results
        except Exception as e:
            logger.debug("DOAJ search failed: %s", e)
            return []

    async def _openalex_search(self, query: str, count: int) -> List[SearchResult]:
        """OpenAlex scholarly works (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.openalex.org/works",
                                   params={"search": query, "per_page": min(count, 25),
                                           "mailto": "team@velariq.ai"})
                if resp.status_code != 200:
                    return []
                results = []
                for work in resp.json().get("results", [])[:count]:
                    title = work.get("title", "")
                    doi = work.get("doi", "")
                    year = work.get("publication_year", "")
                    cited = work.get("cited_by_count", 0)
                    venue = work.get("primary_location", {}) or {}
                    journal = (venue.get("source", {}) or {}).get("display_name", "")
                    url = doi if doi else work.get("id", "")
                    results.append(SearchResult(
                        title=title, url=url,
                        snippet=f"{title}. {journal} ({year}). Cited: {cited}",
                        source="openalex"))
                return results
        except Exception as e:
            logger.debug("OpenAlex search failed: %s", e)
            return []

    async def _core_ac_search(self, query: str, count: int) -> List[SearchResult]:
        """CORE aggregated open access (key optional via CORE_API_KEY)."""
        try:
            key = os.environ.get("CORE_API_KEY", "")
            if not key:
                return []
            async with await self._src_client() as c:
                resp = await c.get("https://api.core.ac.uk/v3/search/works",
                                   params={"q": query, "limit": min(count, 20)},
                                   headers={"Authorization": f"Bearer {key}"})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("results", [])[:count]:
                    title = item.get("title", "")
                    abstract = (item.get("abstract", "") or "")[:300]
                    doi = item.get("doi", "")
                    url = f"https://doi.org/{doi}" if doi else item.get("downloadUrl", "")
                    results.append(SearchResult(
                        title=title, url=url, snippet=abstract, source="core_ac"))
                return results
        except Exception as e:
            logger.debug("CORE search failed: %s", e)
            return []

    async def _pdb_search(self, query: str, count: int) -> List[SearchResult]:
        """RCSB Protein Data Bank (free, no key)."""
        try:
            async with await self._src_client() as c:
                payload = {
                    "query": {"type": "terminal", "service": "full_text",
                              "parameters": {"value": query}},
                    "return_type": "entry",
                    "request_options": {"paginate": {"start": 0, "rows": min(count, 20)}},
                }
                resp = await c.post("https://search.rcsb.org/rcsbsearch/v2/query",
                                    json=payload)
                if resp.status_code != 200:
                    return []
                results = []
                for hit in resp.json().get("result_set", [])[:count]:
                    pdb_id = hit.get("identifier", "")
                    score = hit.get("score", 0)
                    results.append(SearchResult(
                        title=f"PDB: {pdb_id}", url=f"https://www.rcsb.org/structure/{pdb_id}",
                        snippet=f"Protein Data Bank structure {pdb_id} (score: {score:.2f})",
                        source="pdb"))
                return results
        except Exception as e:
            logger.debug("PDB search failed: %s", e)
            return []

    async def _orcid_search(self, query: str, count: int) -> List[SearchResult]:
        """ORCID researcher profiles (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://pub.orcid.org/v3.0/search/",
                                   params={"q": query, "rows": min(count, 20)},
                                   headers={"Accept": "application/json"})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("result", [])[:count]:
                    record = item.get("orcid-identifier", {})
                    orcid_id = record.get("path", "")
                    uri = record.get("uri", f"https://orcid.org/{orcid_id}")
                    results.append(SearchResult(
                        title=f"ORCID: {orcid_id}", url=uri,
                        snippet=f"Researcher ORCID profile: {orcid_id}",
                        source="orcid"))
                return results
        except Exception as e:
            logger.debug("ORCID search failed: %s", e)
            return []

    async def _ror_search(self, query: str, count: int) -> List[SearchResult]:
        """ROR Research Organization Registry (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.ror.org/organizations",
                                   params={"query": query, "page": 1})
                if resp.status_code != 200:
                    return []
                results = []
                for org in resp.json().get("items", [])[:count]:
                    name = org.get("name", "")
                    country = org.get("country", {}).get("country_name", "")
                    ror_id = org.get("id", "")
                    types = ", ".join(org.get("types", []))
                    results.append(SearchResult(
                        title=name, url=ror_id,
                        snippet=f"{name} ({country}). Type: {types}",
                        source="ror"))
                return results
        except Exception as e:
            logger.debug("ROR search failed: %s", e)
            return []

    async def _gutenberg_search(self, query: str, count: int) -> List[SearchResult]:
        """Project Gutenberg books (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://gutendex.com/books/",
                                   params={"search": query, "page": 1})
                if resp.status_code != 200:
                    return []
                results = []
                for book in resp.json().get("results", [])[:count]:
                    title = book.get("title", "")
                    authors = book.get("authors", [])
                    author_str = ", ".join(a.get("name", "") for a in authors[:3])
                    book_id = book.get("id", "")
                    results.append(SearchResult(
                        title=title, url=f"https://www.gutenberg.org/ebooks/{book_id}",
                        snippet=f"{title} by {author_str}. Downloads: {book.get('download_count', 0)}",
                        source="gutenberg"))
                return results
        except Exception as e:
            logger.debug("Gutenberg search failed: %s", e)
            return []

    # ── Financial / Business Sources ───────────────────────────────────────

    async def _alpha_vantage_search(self, query: str, count: int) -> List[SearchResult]:
        """Alpha Vantage stock data (key via ALPHA_VANTAGE_KEY)."""
        try:
            key = os.environ.get("ALPHA_VANTAGE_KEY", "")
            if not key:
                return []
            async with await self._src_client() as c:
                resp = await c.get("https://www.alphavantage.co/query",
                                   params={"function": "SYMBOL_SEARCH", "keywords": query,
                                           "apikey": key})
                if resp.status_code != 200:
                    return []
                results = []
                for match in resp.json().get("bestMatches", [])[:count]:
                    symbol = match.get("1. symbol", "")
                    name = match.get("2. name", "")
                    region = match.get("4. region", "")
                    results.append(SearchResult(
                        title=f"{symbol} — {name}", url=f"https://www.alphavantage.co/query?function=OVERVIEW&symbol={symbol}&apikey={key}",
                        snippet=f"{name} ({symbol}). Region: {region}. Type: {match.get('3. type', '')}",
                        source="alpha_vantage"))
                return results
        except Exception as e:
            logger.debug("Alpha Vantage search failed: %s", e)
            return []

    async def _opencorporates_search(self, query: str, count: int) -> List[SearchResult]:
        """OpenCorporates company search (free tier)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.opencorporates.com/v0.4/companies/search",
                                   params={"q": query, "per_page": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for co in resp.json().get("results", {}).get("companies", [])[:count]:
                    company = co.get("company", {})
                    name = company.get("name", "")
                    jurisdiction = company.get("jurisdiction_code", "")
                    status = company.get("current_status", "")
                    url = company.get("opencorporates_url", "")
                    results.append(SearchResult(
                        title=name, url=url,
                        snippet=f"{name}. Jurisdiction: {jurisdiction}. Status: {status}. Number: {company.get('company_number', '')}",
                        source="opencorporates"))
                return results
        except Exception as e:
            logger.debug("OpenCorporates search failed: %s", e)
            return []

    async def _ecb_search(self, query: str, count: int) -> List[SearchResult]:
        """ECB Statistical Data Warehouse (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://sdw-wsrest.ecb.europa.eu/service/dataflow/ECB",
                                   headers={"Accept": "application/json"})
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                structures = resp.json().get("structure", {}).get("dataflows", [])
                for flow in structures:
                    name = flow.get("name", "")
                    flow_id = flow.get("id", "")
                    if any(w in str(name).lower() for w in q_lower.split() if len(w) > 2):
                        results.append(SearchResult(
                            title=str(name), url=f"https://sdw.ecb.europa.eu/browse.do?node={flow_id}",
                            snippet=f"ECB data: {name}", source="ecb"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("ECB search failed: %s", e)
            return []

    async def _coingecko_search(self, query: str, count: int) -> List[SearchResult]:
        """CoinGecko cryptocurrency data (free tier)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.coingecko.com/api/v3/search",
                                   params={"query": query})
                if resp.status_code != 200:
                    return []
                results = []
                for coin in resp.json().get("coins", [])[:count]:
                    name = coin.get("name", "")
                    symbol = coin.get("symbol", "").upper()
                    coin_id = coin.get("id", "")
                    rank = coin.get("market_cap_rank", "N/A")
                    results.append(SearchResult(
                        title=f"{name} ({symbol})", url=f"https://www.coingecko.com/en/coins/{coin_id}",
                        snippet=f"{name} ({symbol}). Market cap rank: {rank}",
                        source="coingecko"))
                return results
        except Exception as e:
            logger.debug("CoinGecko search failed: %s", e)
            return []

    async def _quandl_search(self, query: str, count: int) -> List[SearchResult]:
        """Nasdaq Data Link / Quandl (key optional via QUANDL_API_KEY)."""
        try:
            key = os.environ.get("QUANDL_API_KEY", "")
            params: Dict[str, Any] = {"query": query, "per_page": min(count, 20)}
            if key:
                params["api_key"] = key
            async with await self._src_client() as c:
                resp = await c.get("https://data.nasdaq.com/api/v3/datasets.json", params=params)
                if resp.status_code != 200:
                    return []
                results = []
                for ds in resp.json().get("datasets", [])[:count]:
                    name = ds.get("name", "")
                    code = ds.get("database_code", "")
                    ds_code = ds.get("dataset_code", "")
                    results.append(SearchResult(
                        title=name, url=f"https://data.nasdaq.com/data/{code}/{ds_code}",
                        snippet=f"{ds.get('description', '')[:300]}",
                        source="quandl"))
                return results
        except Exception as e:
            logger.debug("Quandl search failed: %s", e)
            return []

    async def _bis_search(self, query: str, count: int) -> List[SearchResult]:
        """BIS statistics (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://stats.bis.org/api/v2/dataflow/BIS",
                                   headers={"Accept": "application/json"})
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for flow in resp.json().get("data", {}).get("dataflows", []):
                    name = flow.get("name", "")
                    if any(w in str(name).lower() for w in q_lower.split() if len(w) > 2):
                        results.append(SearchResult(
                            title=str(name), url="https://stats.bis.org",
                            snippet=f"BIS: {name}", source="bis"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("BIS search failed: %s", e)
            return []

    # ── Technical / Developer Sources ──────────────────────────────────────

    async def _crates_io_search(self, query: str, count: int) -> List[SearchResult]:
        """crates.io Rust packages (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://crates.io/api/v1/crates",
                                   params={"q": query, "per_page": min(count, 20)},
                                   headers={"User-Agent": "PRISM-NRS/2.0 (team@velariq.ai)"})
                if resp.status_code != 200:
                    return []
                results = []
                for crate in resp.json().get("crates", [])[:count]:
                    name = crate.get("name", "")
                    desc = crate.get("description", "") or ""
                    dl = crate.get("downloads", 0)
                    results.append(SearchResult(
                        title=name, url=f"https://crates.io/crates/{name}",
                        snippet=f"{desc[:300]}. Downloads: {dl:,}",
                        source="crates_io"))
                return results
        except Exception as e:
            logger.debug("crates.io search failed: %s", e)
            return []

    async def _rubygems_search(self, query: str, count: int) -> List[SearchResult]:
        """RubyGems (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://rubygems.org/api/v1/search.json",
                                   params={"query": query, "page": 1})
                if resp.status_code != 200:
                    return []
                results = []
                for gem in resp.json()[:count]:
                    name = gem.get("name", "")
                    info = gem.get("info", "")[:300]
                    dl = gem.get("downloads", 0)
                    results.append(SearchResult(
                        title=name, url=f"https://rubygems.org/gems/{name}",
                        snippet=f"{info}. Downloads: {dl:,}",
                        source="rubygems"))
                return results
        except Exception as e:
            logger.debug("RubyGems search failed: %s", e)
            return []

    async def _hex_pm_search(self, query: str, count: int) -> List[SearchResult]:
        """Hex.pm Elixir/Erlang packages (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://hex.pm/api/packages",
                                   params={"search": query, "sort": "recent_downloads",
                                           "page": 1})
                if resp.status_code != 200:
                    return []
                results = []
                for pkg in resp.json()[:count]:
                    name = pkg.get("name", "")
                    meta = pkg.get("meta", {})
                    desc = meta.get("description", "")[:300]
                    dl = pkg.get("downloads", {}).get("all", 0)
                    results.append(SearchResult(
                        title=name, url=f"https://hex.pm/packages/{name}",
                        snippet=f"{desc}. Downloads: {dl:,}",
                        source="hex_pm"))
                return results
        except Exception as e:
            logger.debug("Hex.pm search failed: %s", e)
            return []

    async def _packagist_search(self, query: str, count: int) -> List[SearchResult]:
        """Packagist PHP packages (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://packagist.org/search.json",
                                   params={"q": query, "per_page": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for pkg in resp.json().get("results", [])[:count]:
                    name = pkg.get("name", "")
                    desc = pkg.get("description", "")[:300]
                    dl = pkg.get("downloads", 0)
                    results.append(SearchResult(
                        title=name, url=pkg.get("url", f"https://packagist.org/packages/{name}"),
                        snippet=f"{desc}. Downloads: {dl:,}",
                        source="packagist"))
                return results
        except Exception as e:
            logger.debug("Packagist search failed: %s", e)
            return []

    async def _nuget_search(self, query: str, count: int) -> List[SearchResult]:
        """NuGet .NET packages (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://azuresearch-usnc.nuget.org/query",
                                   params={"q": query, "take": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for pkg in resp.json().get("data", [])[:count]:
                    pkg_id = pkg.get("id", "")
                    desc = pkg.get("description", "")[:300]
                    dl = pkg.get("totalDownloads", 0)
                    results.append(SearchResult(
                        title=pkg_id, url=f"https://www.nuget.org/packages/{pkg_id}",
                        snippet=f"{desc}. Downloads: {dl:,}",
                        source="nuget"))
                return results
        except Exception as e:
            logger.debug("NuGet search failed: %s", e)
            return []

    async def _conda_forge_search(self, query: str, count: int) -> List[SearchResult]:
        """Conda-Forge / Anaconda packages (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.anaconda.org/search",
                                   params={"name": query})
                if resp.status_code != 200:
                    return []
                results = []
                for pkg in resp.json()[:count]:
                    name = pkg.get("name", "")
                    summary = pkg.get("summary", "")[:300]
                    owner = pkg.get("owner", "")
                    ndownloads = pkg.get("ndownloads", 0)
                    results.append(SearchResult(
                        title=f"{owner}/{name}", url=f"https://anaconda.org/{owner}/{name}",
                        snippet=f"{summary}. Downloads: {ndownloads:,}",
                        source="conda_forge"))
                return results
        except Exception as e:
            logger.debug("Conda-Forge search failed: %s", e)
            return []

    async def _cpan_search(self, query: str, count: int) -> List[SearchResult]:
        """MetaCPAN Perl modules (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://fastapi.metacpan.org/v1/module/_search",
                                   params={"q": query, "size": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for hit in resp.json().get("hits", {}).get("hits", [])[:count]:
                    src = hit.get("_source", {})
                    module = src.get("module", [{}])
                    name = module[0].get("name", "") if module else src.get("name", "")
                    abstract = src.get("abstract", "")[:300]
                    dist = src.get("distribution", "")
                    results.append(SearchResult(
                        title=name, url=f"https://metacpan.org/pod/{name}",
                        snippet=f"{abstract}. Dist: {dist}",
                        source="cpan"))
                return results
        except Exception as e:
            logger.debug("MetaCPAN search failed: %s", e)
            return []

    async def _hackage_search(self, query: str, count: int) -> List[SearchResult]:
        """Hackage Haskell packages (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://hackage.haskell.org/packages/search",
                                   params={"terms": query},
                                   headers={"Accept": "application/json"})
                if resp.status_code != 200:
                    return []
                results = []
                for pkg in (resp.json() if isinstance(resp.json(), list) else [])[:count]:
                    name = pkg.get("name", "") if isinstance(pkg, dict) else str(pkg)
                    results.append(SearchResult(
                        title=name, url=f"https://hackage.haskell.org/package/{name}",
                        snippet=f"Haskell package: {name}",
                        source="hackage"))
                return results
        except Exception as e:
            logger.debug("Hackage search failed: %s", e)
            return []

    async def _w3c_search(self, query: str, count: int) -> List[SearchResult]:
        """W3C Web Specifications (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://api.w3.org/specifications",
                                   params={"embed": "1", "items": min(count, 20)},
                                   headers={"Accept": "application/json"})
                if resp.status_code != 200:
                    return []
                results = []
                q_lower = query.lower()
                for spec in resp.json().get("_embedded", {}).get("specifications", []):
                    title = spec.get("title", "")
                    shortname = spec.get("shortname", "")
                    if any(w in title.lower() for w in q_lower.split() if len(w) > 2):
                        results.append(SearchResult(
                            title=title, url=f"https://www.w3.org/TR/{shortname}/",
                            snippet=f"W3C Specification: {title} ({shortname})",
                            source="w3c"))
                        if len(results) >= count:
                            break
                return results
        except Exception as e:
            logger.debug("W3C search failed: %s", e)
            return []

    # ── Real-Time / News Sources ───────────────────────────────────────────

    async def _event_registry_search(self, query: str, count: int) -> List[SearchResult]:
        """Event Registry global news (key via EVENT_REGISTRY_KEY)."""
        try:
            key = os.environ.get("EVENT_REGISTRY_KEY", "")
            if not key:
                return []
            async with await self._src_client() as c:
                resp = await c.get("https://eventregistry.org/api/v1/article/getArticles",
                                   params={"apiKey": key, "keyword": query,
                                           "articlesCount": min(count, 20), "resultType": "articles"})
                if resp.status_code != 200:
                    return []
                results = []
                for art in resp.json().get("articles", {}).get("results", [])[:count]:
                    title = art.get("title", "")
                    body = art.get("body", "")[:300]
                    url = art.get("url", "")
                    results.append(SearchResult(
                        title=title, url=url, snippet=body,
                        source="event_registry"))
                return results
        except Exception as e:
            logger.debug("Event Registry search failed: %s", e)
            return []

    async def _common_crawl_search(self, query: str, count: int) -> List[SearchResult]:
        """Common Crawl index (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://index.commoncrawl.org/CC-MAIN-2024-10-index",
                                   params={"url": f"*{query}*", "output": "json",
                                           "limit": min(count, 10)})
                if resp.status_code != 200:
                    return []
                results = []
                for line in resp.text.strip().split("\n")[:count]:
                    try:
                        import json as _json
                        item = _json.loads(line)
                        url = item.get("url", "")
                        results.append(SearchResult(
                            title=url[:100], url=url,
                            snippet=f"Common Crawl: {url}. Status: {item.get('status', '')}",
                            source="common_crawl"))
                    except Exception:
                        continue
                return results
        except Exception as e:
            logger.debug("Common Crawl search failed: %s", e)
            return []

    async def _wayback_search(self, query: str, count: int) -> List[SearchResult]:
        """Internet Archive Wayback Machine CDX (free, no key)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://web.archive.org/cdx/search/cdx",
                                   params={"url": query, "output": "json",
                                           "limit": min(count, 20), "fl": "timestamp,original,statuscode"})
                if resp.status_code != 200:
                    return []
                results = []
                rows = resp.json()
                for row in rows[1:count + 1] if len(rows) > 1 else []:
                    ts, url, status = row[0], row[1], row[2] if len(row) > 2 else ""
                    results.append(SearchResult(
                        title=f"Wayback: {url}", url=f"https://web.archive.org/web/{ts}/{url}",
                        snippet=f"Archived {ts[:4]}-{ts[4:6]}-{ts[6:8]}. Status: {status}",
                        source="wayback"))
                return results
        except Exception as e:
            logger.debug("Wayback search failed: %s", e)
            return []

    async def _ap_news_search(self, query: str, count: int) -> List[SearchResult]:
        """AP News search (free, public search page scrape)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get("https://afs-prod.appspot.com/api/v2/search",
                                   params={"q": query, "limit": min(count, 10)})
                if resp.status_code != 200:
                    return []
                results = []
                for card in resp.json().get("cards", [])[:count]:
                    contents = card.get("contents", [{}])
                    if not contents:
                        continue
                    item = contents[0]
                    headline = item.get("headline", "")
                    blurb = item.get("blurb", "")[:300]
                    slug = item.get("localLinkUrl", item.get("storyId", ""))
                    results.append(SearchResult(
                        title=headline, url=f"https://apnews.com/{slug}" if slug else "https://apnews.com",
                        snippet=blurb, source="ap_news"))
                return results
        except Exception as e:
            logger.debug("AP News search failed: %s", e)
            return []

    async def _rss_feed_search(self, query: str, count: int) -> List[SearchResult]:
        """Configurable RSS/Atom feed aggregator. Reads NRS_RSS_FEEDS env (comma-separated URLs)."""
        try:
            feeds_env = os.environ.get("NRS_RSS_FEEDS", "")
            if not feeds_env:
                return []
            feed_urls = [u.strip() for u in feeds_env.split(",") if u.strip()]
            results: List[SearchResult] = []
            q_lower = query.lower()
            async with await self._src_client() as c:
                for feed_url in feed_urls[:5]:
                    try:
                        resp = await c.get(feed_url)
                        if resp.status_code != 200:
                            continue
                        for title_match in re.finditer(r"<title>([^<]+)</title>", resp.text):
                            title = title_match.group(1)
                            if any(w in title.lower() for w in q_lower.split() if len(w) > 3):
                                link_match = re.search(r"<link>([^<]+)</link>", resp.text[title_match.end():title_match.end() + 500])
                                url = link_match.group(1) if link_match else feed_url
                                results.append(SearchResult(
                                    title=title, url=url,
                                    snippet=title, source="rss_feed"))
                                if len(results) >= count:
                                    return results
                    except Exception:
                        continue
            return results
        except Exception as e:
            logger.debug("RSS feed search failed: %s", e)
            return []

    # ── Knowledge Base Sources ─────────────────────────────────────────────

    async def _dbpedia_search(self, query: str, count: int) -> List[SearchResult]:
        """DBpedia SPARQL endpoint (free, no key)."""
        try:
            sparql = f"""
            SELECT ?s ?label ?abstract WHERE {{
                ?s rdfs:label ?label .
                ?s dbo:abstract ?abstract .
                FILTER(LANG(?label) = "en" && LANG(?abstract) = "en")
                FILTER(CONTAINS(LCASE(?label), "{query.lower()[:50]}"))
            }} LIMIT {min(count, 10)}
            """
            async with await self._src_client() as c:
                resp = await c.get("https://dbpedia.org/sparql",
                                   params={"query": sparql, "format": "application/json"})
                if resp.status_code != 200:
                    return []
                results = []
                for binding in resp.json().get("results", {}).get("bindings", [])[:count]:
                    label = binding.get("label", {}).get("value", "")
                    abstract = binding.get("abstract", {}).get("value", "")[:400]
                    uri = binding.get("s", {}).get("value", "")
                    results.append(SearchResult(
                        title=label, url=uri,
                        snippet=abstract, source="dbpedia"))
                return results
        except Exception as e:
            logger.debug("DBpedia search failed: %s", e)
            return []

    async def _conceptnet_search(self, query: str, count: int) -> List[SearchResult]:
        """ConceptNet commonsense knowledge (free, no key)."""
        try:
            term = query.lower().replace(" ", "_")
            async with await self._src_client() as c:
                resp = await c.get(f"https://api.conceptnet.io/c/en/{term}",
                                   params={"limit": min(count, 20)})
                if resp.status_code != 200:
                    resp = await c.get(f"https://api.conceptnet.io/query",
                                       params={"node": f"/c/en/{term}", "limit": min(count, 20)})
                    if resp.status_code != 200:
                        return []
                results = []
                for edge in resp.json().get("edges", [])[:count]:
                    rel = edge.get("rel", {}).get("label", "")
                    start = edge.get("start", {}).get("label", "")
                    end = edge.get("end", {}).get("label", "")
                    weight = edge.get("weight", 0)
                    surface = edge.get("surfaceText", "") or f"{start} {rel} {end}"
                    results.append(SearchResult(
                        title=surface, url=edge.get("@id", f"https://conceptnet.io{edge.get('@id', '')}"),
                        snippet=f"{start} —[{rel}]→ {end} (weight: {weight:.1f})",
                        source="conceptnet"))
                return results
        except Exception as e:
            logger.debug("ConceptNet search failed: %s", e)
            return []

    async def _wordnet_search(self, query: str, count: int) -> List[SearchResult]:
        """WordNet lexical database via Open Multilingual Wordnet API (free)."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(f"https://api.conceptnet.io/related/c/en/{query.lower().replace(' ', '_')}",
                                   params={"limit": min(count, 20)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("related", [])[:count]:
                    term_id = item.get("@id", "")
                    label = term_id.split("/")[-1].replace("_", " ") if term_id else ""
                    weight = item.get("weight", 0)
                    results.append(SearchResult(
                        title=f"{label} (related to {query})",
                        url=f"https://conceptnet.io{term_id}",
                        snippet=f"Semantic relation: {query} ↔ {label} (weight: {weight:.3f})",
                        source="wordnet"))
                return results
        except Exception as e:
            logger.debug("WordNet search failed: %s", e)
            return []

    async def _yago_search(self, query: str, count: int) -> List[SearchResult]:
        """YAGO knowledge base (free SPARQL endpoint)."""
        try:
            sparql = f"""
            SELECT ?entity ?label WHERE {{
                ?entity rdfs:label ?label .
                FILTER(LANG(?label) = "en")
                FILTER(CONTAINS(LCASE(?label), "{query.lower()[:50]}"))
            }} LIMIT {min(count, 10)}
            """
            async with await self._src_client() as c:
                resp = await c.get("https://yago-knowledge.org/sparql/query",
                                   params={"query": sparql, "format": "json"})
                if resp.status_code != 200:
                    return []
                results = []
                for binding in resp.json().get("results", {}).get("bindings", [])[:count]:
                    label = binding.get("label", {}).get("value", "")
                    uri = binding.get("entity", {}).get("value", "")
                    results.append(SearchResult(
                        title=label, url=uri,
                        snippet=f"YAGO entity: {label}", source="yago"))
                return results
        except Exception as e:
            logger.debug("YAGO search failed: %s", e)
            return []

    async def _umls_search(self, query: str, count: int) -> List[SearchResult]:
        """UMLS Metathesaurus (key via UMLS_API_KEY)."""
        try:
            key = os.environ.get("UMLS_API_KEY", "")
            if not key:
                return []
            async with await self._src_client() as c:
                resp = await c.get("https://uts-ws.nlm.nih.gov/rest/search/current",
                                   params={"string": query, "apiKey": key,
                                           "pageSize": min(count, 25)})
                if resp.status_code != 200:
                    return []
                results = []
                for item in resp.json().get("result", {}).get("results", [])[:count]:
                    name = item.get("name", "")
                    cui = item.get("ui", "")
                    root_source = item.get("rootSource", "")
                    results.append(SearchResult(
                        title=name, url=f"https://uts.nlm.nih.gov/uts/umls/concept/{cui}",
                        snippet=f"UMLS: {name} (CUI: {cui}). Source: {root_source}",
                        source="umls"))
                return results
        except Exception as e:
            logger.debug("UMLS search failed: %s", e)
            return []

    async def _materials_project_search(
        self, query: str, count: int,
    ) -> List[SearchResult]:
        """Materials Project — materials science database."""
        try:
            async with await self._src_client() as c:
                resp = await c.get(
                    "https://api.materialsproject.org/materials/summary/",
                    params={"keywords": query, "_limit": min(count, 10),
                            "_fields": "material_id,formula_pretty,symmetry"},
                    headers={"X-API-KEY": os.environ.get("MP_API_KEY", "")},
                )
                if resp.status_code != 200:
                    return []
                data = resp.json().get("data", [])
                results: List[SearchResult] = []
                for item in data[:count]:
                    mid = item.get("material_id", "")
                    formula = item.get("formula_pretty", mid)
                    sym = item.get("symmetry", {})
                    crystal = sym.get("crystal_system", "")
                    snippet = f"{formula} ({mid}). Crystal system: {crystal}."
                    results.append(SearchResult(
                        title=formula,
                        url=f"https://materialsproject.org/materials/{mid}",
                        snippet=snippet[:500],
                        source="materials_project"))
                return results
        except Exception as e:
            logger.debug("Materials Project search failed: %s", e)
            return []

    # ── Domain-Aware Router ──────────────────────────────────────────────

    _SOURCE_METHODS: Dict[str, str] = {
        # ── Original 22 ──
        "pubmed": "_pubmed_search",
        "openfda": "_openfda_search",
        "clinicaltrials": "_clinicaltrials_search",
        "arxiv": "_arxiv_search",
        "semantic_scholar": "_semantic_scholar_search",
        "oeis": "_oeis_search",
        "courtlistener": "_courtlistener_search",
        "congress": "_congress_search",
        "fred": "_fred_search",
        "world_bank": "_world_bank_search",
        "geonames": "_geonames_search",
        "wikidata": "_wikidata_search",
        "stackexchange": "_stackexchange_search",
        "sec_edgar": "_sec_edgar_search",
        "newsapi": "_newsapi_search",
        "open_library": "_open_library_search",
        "wolfram": "_wolfram_search",
        "wikipedia": "_wikipedia_search",
        "ddg_api": "_ddg_api_search",
        "github": "_github_search",
        "nominatim": "_nominatim_search",
        "gdelt": "_gdelt_search",
        "wikinews": "_wikinews_search",
        # ── Government / Official (19) ──
        "data_gov": "_data_gov_search",
        "eu_open_data": "_eu_open_data_search",
        "oecd": "_oecd_search",
        "imf": "_imf_search",
        "who_gho": "_who_gho_search",
        "noaa": "_noaa_search",
        "usgs": "_usgs_search",
        "nasa": "_nasa_search",
        "uk_parliament": "_uk_parliament_search",
        "eurlex": "_eurlex_search",
        "federal_register": "_federal_register_search",
        "epa": "_epa_search",
        "bls": "_bls_search",
        "census": "_census_search",
        "fao": "_fao_search",
        "eurostat": "_eurostat_search",
        "uspto": "_uspto_search",
        "eia": "_eia_search",
        "un_data": "_imf_search",
        # ── Academic / Scientific (21) ──
        "crossref": "_crossref_search",
        "dblp": "_dblp_search",
        "biorxiv": "_biorxiv_search",
        "medrxiv": "_medrxiv_search",
        "chebi": "_chebi_search",
        "uniprot": "_uniprot_search",
        "genbank": "_genbank_search",
        "kegg": "_kegg_search",
        "ads_nasa": "_ads_nasa_search",
        "inspire_hep": "_inspire_hep_search",
        "zbmath": "_zbmath_search",
        "springer": "_springer_search",
        "plos": "_plos_search",
        "doaj": "_doaj_search",
        "openalex": "_openalex_search",
        "core_ac": "_core_ac_search",
        "pdb": "_pdb_search",
        "orcid": "_orcid_search",
        "ror": "_ror_search",
        "gutenberg": "_gutenberg_search",
        "nature": "_crossref_search",
        "materials_project": "_materials_project_search",
        # ── Financial / Business (7) ──
        "alpha_vantage": "_alpha_vantage_search",
        "opencorporates": "_opencorporates_search",
        "ecb": "_ecb_search",
        "coingecko": "_coingecko_search",
        "quandl": "_quandl_search",
        "bis": "_bis_search",
        "iex": "_alpha_vantage_search",
        # ── Technical / Developer (10) ──
        "crates_io": "_crates_io_search",
        "rubygems": "_rubygems_search",
        "hex_pm": "_hex_pm_search",
        "packagist": "_packagist_search",
        "nuget": "_nuget_search",
        "conda_forge": "_conda_forge_search",
        "cpan": "_cpan_search",
        "hackage": "_hackage_search",
        "w3c": "_w3c_search",
        "mdn": "_w3c_search",
        # ── Real-Time / News (5) ──
        "event_registry": "_event_registry_search",
        "common_crawl": "_common_crawl_search",
        "wayback": "_wayback_search",
        "ap_news": "_ap_news_search",
        "rss_feed": "_rss_feed_search",
        # ── Knowledge Bases (5) ──
        "dbpedia": "_dbpedia_search",
        "conceptnet": "_conceptnet_search",
        "wordnet": "_wordnet_search",
        "yago": "_yago_search",
        "umls": "_umls_search",
    }

    @staticmethod
    def _kw_in_text(kw: str, text: str, text_words: set) -> bool:
        if " " in kw:
            return kw in text
        return kw in text_words

    def _detect_query_domain(self, query: str) -> str:
        """Lightweight domain detection mirroring GenerativeEngine signals."""
        ql = query.lower()
        ql_words = {w.strip(".,;:!?\"'()-") for w in ql.split()}
        scores: Dict[str, int] = {}
        _signals = {
            "medical": ["drug", "treatment", "disease", "symptom", "patient", "clinical",
                        "therapy", "diagnosis", "vaccine", "cancer", "blood", "surgery",
                        "hospital", "doctor", "dose", "pharmaceutical", "fda", "trial"],
            "legal": ["law", "court", "judge", "ruling", "statute", "amendment",
                      "constitutional", "plaintiff", "defendant", "verdict", "legislation",
                      "legal", "attorney", "contract", "liability", "regulation"],
            "science": ["atom", "molecule", "physics", "chemistry", "biology", "quantum",
                        "evolution", "genome", "experiment", "hypothesis", "theory",
                        "research", "electron", "gravity", "species", "cell"],
            "mathematics": ["equation", "theorem", "proof", "integral", "derivative",
                           "matrix", "algebra", "geometry", "probability", "sequence",
                           "prime", "calculus", "polynomial"],
            "financial": ["stock", "market", "gdp", "inflation", "economic", "interest rate",
                         "federal reserve", "bond", "investment", "fiscal", "monetary",
                         "trade", "recession", "employment", "revenue", "sec filing"],
            "geography": ["country", "capital", "continent", "ocean", "mountain", "river",
                         "population", "latitude", "longitude", "border", "region", "city"],
            "technology": ["software", "algorithm", "database", "api", "cloud", "server",
                          "encryption", "machine learning", "neural network", "code",
                          "programming", "compiler", "framework", "docker", "kubernetes"],
            "news": ["breaking", "today", "latest", "2026", "2025", "yesterday",
                     "announced", "reported", "official", "crisis", "election", "conflict"],
        }
        for domain, keywords in _signals.items():
            c = sum(1 for kw in keywords
                    if self._kw_in_text(kw, ql, ql_words))
            if c:
                scores[domain] = c
        if not scores:
            return "general"
        return max(scores, key=scores.get)

    async def domain_search(self, query: str, domain: str = "",
                            count: int = 5) -> List[SearchResult]:
        """Route query to domain-specific authoritative sources in parallel."""
        import asyncio as _aio

        detected = domain or self._detect_query_domain(query)
        source_names = DOMAIN_SOURCE_MAP.get(detected, DOMAIN_SOURCE_MAP["general"])

        tasks = []
        per_source = max(2, count // len(source_names))
        for src_name in source_names:
            method_name = self._SOURCE_METHODS.get(src_name)
            if method_name and hasattr(self, method_name):
                method = getattr(self, method_name)
                tasks.append(_aio.create_task(method(query, per_source)))

        if not tasks:
            return await self.search(query, count=count)

        all_results: List[SearchResult] = []
        done = await _aio.gather(*tasks, return_exceptions=True)
        for batch in done:
            if isinstance(batch, list):
                all_results.extend(batch)

        seen = set()
        deduped = []
        for r in all_results:
            key = r.snippet[:80].lower()
            if key not in seen:
                seen.add(key)
                deduped.append(r)

        return deduped[:count]

    @staticmethod
    def _is_safe_url(url: str) -> bool:
        """Reject URLs targeting private/internal networks (SSRF protection)."""
        import ipaddress
        from urllib.parse import urlparse
        try:
            parsed = urlparse(url)
            hostname = parsed.hostname or ""
            if not hostname:
                return False
            if parsed.scheme not in ("http", "https"):
                return False
            _blocked = {"localhost", "127.0.0.1", "0.0.0.0", "[::1]", "metadata.google.internal"}
            if hostname.lower() in _blocked:
                return False
            try:
                addr = ipaddress.ip_address(hostname)
                if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
                    return False
            except ValueError:
                if hostname.endswith(".internal") or hostname.endswith(".local"):
                    return False
            return True
        except Exception:
            return False

    async def crawl(self, url: str) -> Optional[str]:
        """Direct HTTP crawl -- fetch and extract clean text from a URL."""
        self._crawl_count += 1
        if not self._is_safe_url(url):
            logger.warning("SSRF blocked: %s", url)
            return None
        client = await self._get_client()
        try:
            resp = await client.get(url, timeout=CRAWL_TIMEOUT)
            resp.raise_for_status()

            content_type = resp.headers.get("content-type", "")
            if "text/html" not in content_type and "text/plain" not in content_type:
                return None

            raw = resp.text[:MAX_CRAWL_BYTES]
            return self._extract_text(raw)
        except Exception as e:
            logger.warning("Crawl failed for %s: %s", url, e)
            self._failures += 1
            return None

    def _extract_text(self, html: str) -> str:
        """Extract readable text from HTML. Uses regex stripping as a lightweight
        alternative to full DOM parsing when bs4 is not available."""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")

            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
                tag.decompose()

            text = soup.get_text(separator="\n", strip=True)
        except ImportError:
            text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text).strip()

        lines = [line.strip() for line in text.split("\n") if len(line.strip()) > 20]
        return "\n".join(lines[:100])

    _QUESTION_PREFIXES = [
        "what should i ", "what should we ", "what is the best ",
        "what is ", "what are ", "what's ",
        "how does ", "how do ", "how to ", "how can i ", "how can we ",
        "how is ", "how are ",
        "why is ", "why do ", "why does ", "why are ",
        "tell me about ", "can you explain ", "explain ",
        "describe ", "define ", "what do you know about ",
        "is there ", "are there ", "does ", "do ",
        "can you ", "could you ", "would you ",
        "i want to know ", "i'd like to know ",
    ]

    _TEMPORAL_FILLER = frozenset({
        "tonight", "today", "tomorrow", "yesterday", "now",
        "right now", "currently", "lately", "recently",
        "this morning", "this evening", "this afternoon",
        "this week", "this month", "this year",
    })

    _SEARCH_STOP = frozenset({
        "a", "an", "the", "i", "me", "my", "we", "our", "you", "your",
        "it", "its", "is", "am", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "shall",
        "would", "could", "should", "can", "may", "might",
        "for", "to", "of", "in", "on", "at", "by", "with", "from",
        "and", "or", "but", "not", "so", "if", "then", "than",
        "just", "really", "very", "quite", "some", "any", "all",
        "about", "like", "also", "there", "here", "that", "this",
        "get", "got", "make", "made", "think", "know", "good",
    })

    # Test / harness / debug prefixes and unique nonces have been observed
    # leaking out of /v1/chat/completions into outbound search URLs (e.g.
    # "postrebuild-1776879747: capital of France"). Strip such prefixes
    # before any external HTTP request leaves the worker. See NRS-PERF-001.
    _NONCE_PREFIX_RE = re.compile(
        r"^\s*(?:\[[^\]]{1,40}\][:\-\s]+|"
        r"[A-Za-z][\w-]{0,40}-\d{6,}\s*[:\-]\s+|"
        r"(?:test|debug|probe|harness|nonce|prerebuild|postrebuild)[-_]?\d*\s*[:\-]\s+)",
        re.IGNORECASE,
    )

    def _scrub_nonces(self, query: str) -> str:
        """Strip test / debug / nonce prefixes that should never leave the worker."""
        scrubbed = query
        # Apply repeatedly in case multiple harnesses prefixed the query.
        for _ in range(3):
            new_scrubbed = self._NONCE_PREFIX_RE.sub("", scrubbed, count=1)
            if new_scrubbed == scrubbed:
                break
            scrubbed = new_scrubbed
        return scrubbed.strip() or query.strip()

    def _clean_query_for_search(self, query: str) -> str:
        """Light cleaning for search engines: scrub nonce/debug prefixes,
        remove temporal filler, and trim trailing punctuation. Search
        engines handle natural language well — aggressive stripping
        causes worse results."""
        q = self._scrub_nonces(query.strip()).rstrip("?!.")
        tokens = q.split()
        cleaned = []
        for tok in tokens:
            bare = tok.strip(".,;:!?\"'()-").lower()
            if bare in self._TEMPORAL_FILLER:
                continue
            cleaned.append(tok)
        result = " ".join(cleaned).strip()
        return result if len(result) >= 3 else q

    def _core_topic_words(self, query: str) -> set:
        """Extract the substantive topic words for relevance pre-checking."""
        cleaned = self._clean_query_for_search(query)
        return {w for w in cleaned.split()
                if len(w) > 2 and w not in self._SEARCH_STOP}

    @staticmethod
    def _fact_is_metadata(text: str) -> bool:
        """Detect metadata/boilerplate masquerading as content."""
        low = text.lower().strip()
        if re.match(r"^[\w\s]{2,40}\s*[-–—]\s*wikipedia", low):
            return True
        if re.match(r"^\d{4}-\d{2}-\d{2}", low):
            return True
        if any(low.startswith(p) for p in (
            "search results", "results for", "related topics",
            "see also", "external links", "jump to", "from wikipedia",
            "category:", "template:", "portal:", "file:", "talk:",
        )):
            return True
        if len(low) < 30 and " - " in low:
            return True
        return False

    def _fact_relevant_to_topic(self, fact_text: str, topic_words: set) -> bool:
        """Quick pre-filter: does the fact text touch the core query topic?"""
        if not topic_words:
            return True
        fl = fact_text.lower()
        hits = sum(1 for w in topic_words if w in fl)
        return hits >= 1

    async def retrieve_facts(self, query: str, max_facts: int = 5,
                             domain_hint: str = "") -> List[RetrievedFact]:
        """Full retrieval pipeline: domain sources + general search in parallel -> crawl -> extract."""
        import asyncio as _aio

        if self._offline():
            return []

        fck = self._cache_key(query, domain_hint)
        _domain_cat = "news" if (domain_hint or "").lower() in ("news", "current_events") else "factual"
        _ttl = SEARCH_CACHE_TTL_SEC.get(_domain_cat, DEFAULT_CACHE_TTL)
        cached_facts = self._check_cache(fck, self._fact_cache, _ttl)
        if cached_facts is not None:
            logger.debug("Fact cache hit for: %s", query[:60])
            return cached_facts[:max_facts]

        detected_domain = domain_hint or self._detect_query_domain(query)
        search_query = self._clean_query_for_search(query)
        topic_words = self._core_topic_words(query)

        domain_task = _aio.create_task(
            self.domain_search(search_query, detected_domain, count=max_facts))
        general_task = _aio.create_task(
            self.search(search_query, count=max_facts))
        wolfram_task = _aio.create_task(
            self._wolfram_search(query, count=2))

        domain_results = await domain_task
        general_results = await general_task
        wolfram_results = await wolfram_task

        _confidence_by_source = {
            "pubmed": 0.90, "clinicaltrials": 0.88, "openfda": 0.88,
            "arxiv": 0.85, "semantic_scholar": 0.85,
            "courtlistener": 0.88, "congress": 0.85,
            "fred": 0.90, "world_bank": 0.85, "sec_edgar": 0.85,
            "wolfram_short": 0.90, "wolfram_full": 0.88,
            "wikipedia": 0.75, "wikidata": 0.80,
            "geonames": 0.85, "oeis": 0.90,
            "stackexchange": 0.70, "newsapi": 0.70,
            "ddg_api_abstract": 0.72, "ddg_api_topic": 0.65,
        }

        facts: List[RetrievedFact] = []

        for wr in wolfram_results:
            if wr.snippet and len(wr.snippet) > 10:
                facts.append(RetrievedFact(
                    text=wr.snippet, source_url=wr.url,
                    confidence=_confidence_by_source.get(wr.source, 0.85),
                    domain="wolfram", retrieval_method=wr.source))

        for sr in domain_results:
            if sr.snippet and len(sr.snippet) > 30:
                if self._fact_is_metadata(sr.snippet):
                    continue
                if not self._fact_relevant_to_topic(sr.snippet, topic_words):
                    continue
                facts.append(RetrievedFact(
                    text=sr.snippet, source_url=sr.url,
                    confidence=_confidence_by_source.get(sr.source, 0.80),
                    domain=detected_domain, retrieval_method=sr.source))

        for sr in general_results:
            if sr.snippet and len(sr.snippet) > 30:
                if self._fact_is_metadata(sr.snippet):
                    continue
                if not self._fact_relevant_to_topic(sr.snippet, topic_words):
                    continue
                facts.append(RetrievedFact(
                    text=sr.snippet, source_url=sr.url,
                    confidence=_confidence_by_source.get(sr.source, 0.70),
                    domain="web", retrieval_method=sr.source or "search_snippet"))

        for sr in general_results[:2]:
            crawled = await self.crawl(sr.url)
            if crawled and len(crawled) > 100:
                paragraphs = [p.strip() for p in crawled.split("\n")
                              if len(p.strip()) > 50]
                for para in paragraphs[:3]:
                    text = para[:500]
                    if self._fact_is_metadata(text):
                        continue
                    if not self._fact_relevant_to_topic(text, topic_words):
                        continue
                    facts.append(RetrievedFact(
                        text=text,
                        source_url=sr.url,
                        confidence=0.6,
                        domain="web",
                        retrieval_method="direct_crawl",
                    ))

        seen_hashes = set()
        deduped = []
        for fact in facts:
            if fact.content_hash not in seen_hashes:
                seen_hashes.add(fact.content_hash)
                tier_conf = SOURCE_CREDIBILITY_TIERS.get(fact.retrieval_method, 0.50)
                fact.confidence = max(fact.confidence, tier_conf)
                deduped.append(fact)

        result = deduped[:max_facts]
        if result:
            self._fact_cache[fck] = (time.time(), result)
            if len(self._fact_cache) > 200:
                oldest = min(self._fact_cache, key=lambda k: self._fact_cache[k][0])
                del self._fact_cache[oldest]

        return result

    async def search_code(self, query: str, language: str = "",
                          max_results: int = 5) -> List[Dict[str, Any]]:
        """Code-focused web search — targets documentation, GitHub, and package repos.

        Returns structured code context: snippets, imports, API signatures, examples.
        """
        code_results: List[Dict[str, Any]] = []

        code_query = f"{language} {query} example implementation" if language else f"{query} code example"

        search_results = await self.search(code_query, count=max_results)

        if not search_results or all(sr.source == "wikipedia" for sr in search_results):
            alt_query = f"{query} {language} stackoverflow"
            alt_results = await self.search(alt_query, count=max_results)
            if alt_results:
                search_results = alt_results

        for sr in search_results:
            entry: Dict[str, Any] = {
                "title": sr.title,
                "url": sr.url,
                "snippet": sr.snippet,
                "source": sr.source,
                "type": "search_result",
                "code_blocks": [],
                "imports": [],
                "api_signatures": [],
            }
            code_results.append(entry)

        crawl_targets = [sr for sr in search_results
                         if any(d in sr.url for d in (
                             "github.com", "docs.", "pkg.go.dev", "docs.rs",
                             "developer.mozilla", "cppreference", "pypi.org",
                             "stackoverflow.com",
                         ))][:3]

        for sr in crawl_targets:
            crawled = await self.crawl(sr.url)
            if not crawled:
                continue

            blocks = self._extract_code_blocks(crawled, language)
            imports = self._extract_imports(crawled, language)
            sigs = self._extract_api_signatures(crawled, language)

            for entry in code_results:
                if entry["url"] == sr.url:
                    entry["code_blocks"] = blocks[:5]
                    entry["imports"] = imports[:10]
                    entry["api_signatures"] = sigs[:10]
                    entry["type"] = "crawled"
                    entry["full_text"] = crawled[:3000]
                    break

        return code_results

    async def search_error_fix(self, error_message: str, language: str,
                               code_context: str = "") -> List[str]:
        """Search for fixes to a specific error message encountered during testing."""
        clean_error = error_message.strip().split("\n")[-1][:200]
        query = f"{language} fix {clean_error}"

        results = await self.search(query, count=3)
        fixes: List[str] = []

        for sr in results:
            if sr.snippet and len(sr.snippet) > 30:
                fixes.append(sr.snippet)

        if len(fixes) < 2:
            for sr in results[:2]:
                crawled = await self.crawl(sr.url)
                if crawled:
                    blocks = self._extract_code_blocks(crawled, language)
                    for block in blocks[:2]:
                        fixes.append(block)

        return fixes[:5]

    async def lookup_package_api(self, package_name: str, language: str) -> Dict[str, Any]:
        """Look up a specific package/library API, imports, and usage examples."""
        api_urls = {
            "python": f"https://pypi.org/project/{package_name}/",
            "javascript": f"https://www.npmjs.com/package/{package_name}",
            "typescript": f"https://www.npmjs.com/package/{package_name}",
            "go": f"https://pkg.go.dev/{package_name}",
            "rust": f"https://docs.rs/{package_name}/latest",
            "java": f"https://mvnrepository.com/artifact/{package_name}",
        }

        info: Dict[str, Any] = {
            "package": package_name,
            "language": language,
            "description": "",
            "latest_version": "",
            "usage_examples": [],
            "api_functions": [],
            "install_command": "",
        }

        install_commands = {
            "python": f"pip install {package_name}",
            "javascript": f"npm install {package_name}",
            "typescript": f"npm install {package_name}",
            "go": f"go get {package_name}",
            "rust": f"cargo add {package_name}",
            "java": f"<!-- Maven: {package_name} -->",
        }
        info["install_command"] = install_commands.get(language, "")

        direct_url = api_urls.get(language)
        if direct_url:
            crawled = await self.crawl(direct_url)
            if crawled:
                info["description"] = crawled[:500]
                info["usage_examples"] = self._extract_code_blocks(crawled, language)[:3]
                info["api_functions"] = self._extract_api_signatures(crawled, language)[:10]

        search_results = await self.search(
            f"{package_name} {language} tutorial example usage", count=3)
        for sr in search_results:
            crawled = await self.crawl(sr.url)
            if crawled:
                examples = self._extract_code_blocks(crawled, language)
                info["usage_examples"].extend(examples[:2])

        return info

    def _extract_code_blocks(self, text: str, language: str) -> List[str]:
        """Extract code blocks from crawled text content."""
        blocks: List[str] = []

        for match in re.finditer(
            r'```(?:' + re.escape(language) + r'|' + language[:2] + r')?\s*\n(.*?)```',
            text, re.DOTALL
        ):
            block = match.group(1).strip()
            if len(block) > 20:
                blocks.append(block)

        indent_markers = {
            "python": r'^((?:def |class |import |from |    ).+(?:\n(?:    .+|\s*))*)',
            "javascript": r'^((?:function |const |let |var |import |export ).+(?:\n.*)*?(?:\n\}|;))',
            "typescript": r'^((?:function |const |let |var |import |export |interface ).+(?:\n.*)*?(?:\n\}|;))',
            "go": r'^((?:func |type |import ).+(?:\n.*)*?(?:\n\}))',
            "rust": r'^((?:fn |struct |impl |use |pub ).+(?:\n.*)*?(?:\n\}))',
            "java": r'^((?:public |private |import ).+(?:\n.*)*?(?:\n\}))',
        }
        pattern = indent_markers.get(language)
        if pattern and len(blocks) < 3:
            for match in re.finditer(pattern, text, re.MULTILINE):
                block = match.group(1).strip()
                if 20 < len(block) < 2000:
                    blocks.append(block)

        return blocks[:10]

    def _extract_imports(self, text: str, language: str) -> List[str]:
        """Extract import statements from crawled text."""
        import_patterns = {
            "python": r'^(?:from\s+\S+\s+import\s+.+|import\s+\S+)',
            "javascript": r'^(?:const\s+\{?\s*\w+.*\}?\s*=\s*require\(.+\)|import\s+.+\s+from\s+.+)',
            "typescript": r'^(?:import\s+.+\s+from\s+.+)',
            "go": r'^(?:import\s+(?:"[^"]+"|[\s\S]*?\)))',
            "rust": r'^(?:use\s+\S+;|extern\s+crate\s+\S+;)',
            "java": r'^(?:import\s+[\w.]+\*?;)',
        }
        pattern = import_patterns.get(language)
        if not pattern:
            return []

        imports = set()
        for match in re.finditer(pattern, text, re.MULTILINE):
            imp = match.group(0).strip()
            if imp:
                imports.add(imp)
        return sorted(imports)[:20]

    def _extract_api_signatures(self, text: str, language: str) -> List[str]:
        """Extract function/class/method signatures from crawled text."""
        sig_patterns = {
            "python": r'(?:def|class|async def)\s+\w+\([^)]*\)(?:\s*->.*?)?:',
            "javascript": r'(?:function|async function)\s+\w+\([^)]*\)',
            "typescript": r'(?:function|async function|interface|type|class)\s+\w+[\s\S]*?[{;]',
            "go": r'func\s+(?:\([^)]+\)\s+)?\w+\([^)]*\)(?:\s*(?:\([^)]+\)|\w+))?',
            "rust": r'(?:pub\s+)?fn\s+\w+(?:<[^>]+>)?\([^)]*\)(?:\s*->\s*\S+)?',
            "java": r'(?:public|private|protected)\s+(?:static\s+)?\w+\s+\w+\([^)]*\)',
        }
        pattern = sig_patterns.get(language)
        if not pattern:
            return []

        sigs = set()
        for match in re.finditer(pattern, text):
            sig = match.group(0).strip()
            if len(sig) > 10:
                sigs.add(sig)
        return sorted(sigs)[:20]

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "searches": self._search_count,
            "crawls": self._crawl_count,
            "failures": self._failures,
        }
