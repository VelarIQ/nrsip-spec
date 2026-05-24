"""NRS Semantic Similarity & Understanding Engine.

Replaces keyword matching with real semantic understanding using
TF-IDF, BM25, synonym expansion, and concept networks.

Pure Python — no external ML dependencies (no torch, transformers, numpy).
Implements a real Porter Stemmer, proper log-scaled TF-IDF, standard Okapi
BM25 with k1/b parameters, sparse-vector cosine similarity, and a pre-built
concept network with 120+ synonym groups.

Patent-covered: NRS semantic similarity, concept expansion,
multi-signal ranking, transformer replacement.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Stop words — 230+ common English function words
# ---------------------------------------------------------------------------

_STOP_WORDS: frozenset[str] = frozenset({
    "a", "about", "above", "across", "after", "afterwards", "again",
    "against", "all", "almost", "alone", "along", "already", "also",
    "although", "always", "am", "among", "amongst", "an", "and",
    "another", "any", "anybody", "anyhow", "anyone", "anything",
    "anyway", "anywhere", "are", "aren", "arent", "around", "as", "at",
    "away", "back", "be", "became", "because", "become", "becomes",
    "becoming", "been", "before", "beforehand", "began", "begin",
    "behind", "being", "below", "beneath", "beside", "besides",
    "between", "beyond", "both", "but", "by", "came", "can", "cannot",
    "cant", "could", "couldn", "couldnt", "d", "dare", "did", "didn",
    "didnt", "do", "does", "doesn", "doesnt", "doing", "done", "don",
    "dont", "down", "during", "each", "either", "else", "enough",
    "even", "ever", "every", "everybody", "everyone", "everything",
    "everywhere", "few", "first", "for", "from", "further", "get",
    "gets", "getting", "give", "given", "go", "goes", "going", "gone",
    "got", "gotten", "had", "hadn", "hadnt", "has", "hasn", "hasnt",
    "have", "haven", "havent", "having", "he", "hed", "hell", "her",
    "here", "heres", "hers", "herself", "hes", "him", "himself", "his",
    "how", "however", "hows", "i", "id", "if", "ill", "im", "in",
    "into", "is", "isn", "isnt", "it", "its", "itself", "ive", "just",
    "know", "last", "least", "less", "let", "lets", "like", "likely",
    "ll", "long", "m", "made", "make", "many", "may", "me", "might",
    "mine", "more", "moreover", "most", "much", "must", "mustn",
    "mustnt", "my", "myself", "need", "neither", "never",
    "nevertheless", "new", "next", "no", "nobody", "none", "nor",
    "not", "nothing", "now", "nowhere", "of", "off", "often", "oh",
    "on", "once", "one", "only", "onto", "or", "other", "others",
    "otherwise", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "per", "perhaps", "please", "quite", "rather", "re",
    "really", "right", "s", "said", "same", "say", "says", "shall",
    "shan", "shant", "she", "shed", "shell", "shes", "should",
    "shouldn", "shouldnt", "since", "so", "some", "somebody",
    "somehow", "someone", "something", "sometime", "sometimes",
    "somewhere", "still", "such", "sure", "t", "take", "than", "that",
    "thats", "the", "their", "theirs", "them", "themselves", "then",
    "there", "thereafter", "theres", "these", "they", "theyd",
    "theyll", "theyre", "theyve", "thing", "think", "this", "those",
    "though", "through", "throughout", "till", "to", "together", "too",
    "toward", "towards", "try", "under", "until", "up", "upon", "us",
    "use", "used", "using", "usually", "ve", "very", "want", "was",
    "wasn", "wasnt", "way", "we", "wed", "well", "were", "werent",
    "weve", "what", "whatever", "whats", "when", "whenever", "whens",
    "where", "whereas", "wherever", "wheres", "whether", "which",
    "whichever", "while", "who", "whoever", "whole", "whom", "whos",
    "whose", "why", "whys", "will", "with", "within", "without",
    "won", "wont", "would", "wouldn", "wouldnt", "yet", "you", "youd",
    "youll", "your", "youre", "yours", "yourself", "yourselves",
    "youve",
})


# ═══════════════════════════════════════════════════════════════════════════
# Porter Stemmer
# ═══════════════════════════════════════════════════════════════════════════

class _PorterStemmer:
    """Porter Stemming Algorithm (1980).

    Implements steps 1a, 1b, 1c, 2, 3, 4, 5a, 5b with proper vowel
    measurement, double-consonant detection, and *o-condition checks.
    """

    # Step 2: (m>0) suffix -> replacement
    _STEP2 = [
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
        ("anci", "ance"), ("izer", "ize"), ("abli", "able"),
        ("alli", "al"), ("entli", "ent"), ("eli", "e"),
        ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
        ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
        ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
        ("iviti", "ive"), ("biliti", "ble"), ("logi", "log"),
    ]

    # Step 3: (m>0) suffix -> replacement
    _STEP3 = [
        ("icate", "ic"), ("ative", ""), ("alize", "al"),
        ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", ""),
    ]

    # Step 4: (m>1) suffix -> remove  (ordered long-to-short for overlaps)
    _STEP4 = [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
        "ement", "ment", "ent", "ou", "ism", "ate", "iti", "ous",
        "ive", "ize",
    ]

    # ------------------------------------------------------------------

    def _is_consonant(self, word: str, i: int) -> bool:
        ch = word[i]
        if ch in "aeiou":
            return False
        if ch == "y":
            return i == 0 or not self._is_consonant(word, i - 1)
        return True

    def _measure(self, stem: str) -> int:
        """Measure *m* — number of VC sequences in the stem."""
        if not stem:
            return 0
        cv: list[str] = []
        for i in range(len(stem)):
            tag = "C" if self._is_consonant(stem, i) else "V"
            if not cv or cv[-1] != tag:
                cv.append(tag)
        return "".join(cv).count("VC")

    def _has_vowel(self, stem: str) -> bool:
        return any(not self._is_consonant(stem, i) for i in range(len(stem)))

    def _ends_double_consonant(self, word: str) -> bool:
        return (
            len(word) >= 2
            and word[-1] == word[-2]
            and self._is_consonant(word, len(word) - 1)
        )

    def _ends_cvc(self, word: str) -> bool:
        """*o-condition: ends consonant-vowel-consonant (last C not w/x/y)."""
        if len(word) < 3:
            return False
        return (
            self._is_consonant(word, len(word) - 1)
            and not self._is_consonant(word, len(word) - 2)
            and self._is_consonant(word, len(word) - 3)
            and word[-1] not in "wxy"
        )

    # -- Steps -----------------------------------------------------------

    def _step1a(self, w: str) -> str:
        if w.endswith("sses"):
            return w[:-2]
        if w.endswith("ies"):
            return w[:-2]
        if w.endswith("ss"):
            return w
        if w.endswith("s"):
            return w[:-1]
        return w

    def _step1b(self, w: str) -> str:
        if w.endswith("eed"):
            stem = w[:-3]
            return stem + "ee" if self._measure(stem) > 0 else w

        removed = False
        if w.endswith("ed"):
            stem = w[:-2]
            if self._has_vowel(stem):
                w, removed = stem, True
        elif w.endswith("ing"):
            stem = w[:-3]
            if self._has_vowel(stem):
                w, removed = stem, True

        if removed:
            if w.endswith("at") or w.endswith("bl") or w.endswith("iz"):
                return w + "e"
            if self._ends_double_consonant(w) and w[-1] not in "lsz":
                return w[:-1]
            if self._measure(w) == 1 and self._ends_cvc(w):
                return w + "e"
        return w

    def _step1c(self, w: str) -> str:
        if w.endswith("y") and self._has_vowel(w[:-1]):
            return w[:-1] + "i"
        return w

    def _step2(self, w: str) -> str:
        for suffix, repl in self._STEP2:
            if w.endswith(suffix):
                stem = w[: -len(suffix)]
                return stem + repl if self._measure(stem) > 0 else w
        return w

    def _step3(self, w: str) -> str:
        for suffix, repl in self._STEP3:
            if w.endswith(suffix):
                stem = w[: -len(suffix)]
                return stem + repl if self._measure(stem) > 0 else w
        return w

    def _step4(self, w: str) -> str:
        for suffix in self._STEP4:
            if w.endswith(suffix):
                stem = w[: -len(suffix)]
                return stem if self._measure(stem) > 1 else w
        if w.endswith("ion"):
            stem = w[:-3]
            if stem and stem[-1] in "st" and self._measure(stem) > 1:
                return stem
        return w

    def _step5a(self, w: str) -> str:
        if w.endswith("e"):
            stem = w[:-1]
            m = self._measure(stem)
            if m > 1:
                return stem
            if m == 1 and not self._ends_cvc(stem):
                return stem
        return w

    def _step5b(self, w: str) -> str:
        if (
            self._measure(w) > 1
            and self._ends_double_consonant(w)
            and w[-1] == "l"
        ):
            return w[:-1]
        return w

    # -- Public ----------------------------------------------------------

    def stem(self, word: str) -> str:
        w = word.lower()
        if len(w) <= 2:
            return w
        w = self._step1a(w)
        w = self._step1b(w)
        w = self._step1c(w)
        w = self._step2(w)
        w = self._step3(w)
        w = self._step4(w)
        w = self._step5a(w)
        w = self._step5b(w)
        return w


# ═══════════════════════════════════════════════════════════════════════════
# Text Processor
# ═══════════════════════════════════════════════════════════════════════════

_TOKEN_RE = re.compile(r"[a-z]+")

try:
    from nrsip.unicode_tokenizer import (
        tokenize as _unicode_tokenize,
        is_stop_word as _unicode_is_stop,
    )
    _HAS_UNICODE_TOK = True
except ImportError:
    _HAS_UNICODE_TOK = False


class TextProcessor:
    """Stemming, tokenization, stop-word removal, n-gram extraction.

    Uses the NRS Unicode tokenizer for 150+ language support when
    available; falls back to Latin-only regex for self-contained use.
    """

    def __init__(self) -> None:
        self._stemmer = _PorterStemmer()

    def stem(self, word: str) -> str:
        """Apply Porter Stemmer to *word* (Latin script only; non-Latin
        words are returned unchanged)."""
        if not word or not word.isascii():
            return word
        return self._stemmer.stem(word)

    def tokenize(self, text: str) -> list[str]:
        """Unicode-aware tokenization for any script."""
        if _HAS_UNICODE_TOK:
            return _unicode_tokenize(text)
        return _TOKEN_RE.findall(text.lower())

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        """Filter stop words across all loaded languages."""
        if _HAS_UNICODE_TOK:
            return [t for t in tokens if not _unicode_is_stop(t) and len(t) > 0]
        return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]

    def extract_ngrams(self, tokens: list[str], n: int = 2) -> list[str]:
        """Return n-grams as underscore-joined strings."""
        if len(tokens) < n:
            return []
        return ["_".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

    def normalize(self, text: str) -> list[str]:
        """Full pipeline: tokenize → remove stops → stem (Latin) or pass-through."""
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        return [self.stem(t) for t in tokens]


# ═══════════════════════════════════════════════════════════════════════════
# TF-IDF Engine
# ═══════════════════════════════════════════════════════════════════════════

class TFIDFEngine:
    """Term Frequency–Inverse Document Frequency for semantic similarity.

    Vectors are sparse dicts; cosine similarity avoids materialising
    dense arrays.
    """

    def __init__(self) -> None:
        self._documents: dict[str, list[str]] = {}
        self._idf_cache: dict[str, float] = {}
        self._processor = TextProcessor()
        self._dirty = True

    # -- Corpus management -----------------------------------------------

    def add_document(self, doc_id: str, text: str) -> None:
        """Index *text* under *doc_id*."""
        self._documents[doc_id] = self._processor.normalize(text)
        self._dirty = True

    def remove_document(self, doc_id: str) -> None:
        """Remove a previously-indexed document."""
        self._documents.pop(doc_id, None)
        self._dirty = True

    # -- IDF -------------------------------------------------------------

    def _compute_idf(self) -> None:
        """Recompute IDF for all terms across all documents."""
        if not self._dirty:
            return
        n = len(self._documents)
        if n == 0:
            self._idf_cache.clear()
            self._dirty = False
            return
        df: dict[str, int] = defaultdict(int)
        for tokens in self._documents.values():
            for term in set(tokens):
                df[term] += 1
        self._idf_cache = {t: math.log(n / d) for t, d in df.items()}
        self._dirty = False

    # -- Vectors ---------------------------------------------------------

    def tf_idf(self, doc_id: str) -> dict[str, float]:
        """Get TF-IDF vector for a document."""
        self._compute_idf()
        tokens = self._documents.get(doc_id)
        if not tokens:
            return {}
        tf = Counter(tokens)
        length = len(tokens)
        return {
            t: (c / length) * self._idf_cache.get(t, 0.0)
            for t, c in tf.items()
        }

    # -- Similarity ------------------------------------------------------

    def query_similarity(
        self, query: str, top_k: int = 10
    ) -> list[tuple[str, float]]:
        """Most similar documents to *query* by cosine similarity."""
        self._compute_idf()
        q_tokens = self._processor.normalize(query)
        if not q_tokens or not self._documents:
            return []

        tf_q = Counter(q_tokens)
        q_len = len(q_tokens)
        q_vec = {
            t: (c / q_len) * self._idf_cache.get(t, 0.0)
            for t, c in tf_q.items()
        }

        results: list[tuple[str, float]] = []
        for doc_id in self._documents:
            score = self._cosine(q_vec, self.tf_idf(doc_id))
            if score > 0.0:
                results.append((doc_id, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def document_similarity(self, doc_a: str, doc_b: str) -> float:
        """Cosine similarity between two indexed documents."""
        va = self.tf_idf(doc_a)
        vb = self.tf_idf(doc_b)
        if not va or not vb:
            return 0.0
        return self._cosine(va, vb)

    @staticmethod
    def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        """Cosine similarity between two sparse vectors (dicts)."""
        if not vec_a or not vec_b:
            return 0.0
        # Iterate over the smaller vector for speed
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        dot = sum(v * vec_b[k] for k, v in vec_a.items() if k in vec_b)
        if dot == 0.0:
            return 0.0
        mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
        mag_b = math.sqrt(sum(v * v for v in vec_b.values()))
        denom = mag_a * mag_b
        return dot / denom if denom > 0.0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════
# BM25 Engine
# ═══════════════════════════════════════════════════════════════════════════

class BM25Engine:
    """Okapi BM25 ranking — the gold standard for text retrieval.

    Handles term saturation (diminishing returns for repeated terms)
    and document length normalisation.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._documents: dict[str, list[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._avg_doc_length: float = 0.0
        self._df: dict[str, int] = defaultdict(int)
        self._processor = TextProcessor()

    def add_document(self, doc_id: str, text: str) -> None:
        """Index *text* under *doc_id*.

        Updates average document length and per-term document frequencies
        incrementally.
        """
        tokens = self._processor.normalize(text)
        if doc_id in self._documents:
            self._remove_doc_stats(doc_id)
        self._documents[doc_id] = tokens
        self._doc_lengths[doc_id] = len(tokens)
        for term in set(tokens):
            self._df[term] += 1
        total = sum(self._doc_lengths.values())
        self._avg_doc_length = total / len(self._documents) if self._documents else 0.0

    def remove_document(self, doc_id: str) -> None:
        """Remove a previously-indexed document."""
        if doc_id not in self._documents:
            return
        self._remove_doc_stats(doc_id)
        del self._documents[doc_id]
        del self._doc_lengths[doc_id]
        total = sum(self._doc_lengths.values())
        self._avg_doc_length = total / len(self._documents) if self._documents else 0.0

    def _remove_doc_stats(self, doc_id: str) -> None:
        for term in set(self._documents[doc_id]):
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]

    # -- Scoring ---------------------------------------------------------

    def score(self, query: str) -> list[tuple[str, float]]:
        """Score all documents against *query* using BM25.

        Returns ``(doc_id, score)`` tuples sorted descending by score.
        """
        query_terms = self._processor.normalize(query)
        if not query_terms or not self._documents:
            return []
        results = []
        for doc_id in self._documents:
            s = self._bm25_score(query_terms, doc_id)
            if s > 0.0:
                results.append((doc_id, s))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def _bm25_score(self, query_terms: list[str], doc_id: str) -> float:
        doc = self._documents[doc_id]
        doc_len = self._doc_lengths[doc_id]
        tf = Counter(doc)
        n_docs = len(self._documents)
        avgdl = self._avg_doc_length if self._avg_doc_length > 0.0 else 1.0

        total = 0.0
        for q in query_terms:
            f = tf.get(q, 0)
            if f == 0:
                continue
            df = self._df.get(q, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            num = f * (self._k1 + 1.0)
            den = f + self._k1 * (1.0 - self._b + self._b * doc_len / avgdl)
            total += idf * num / den
        return total


# ═══════════════════════════════════════════════════════════════════════════
# Concept Network — synonym / hypernym / related-term graph
# ═══════════════════════════════════════════════════════════════════════════

# 120+ synonym groups organised by domain.  Each string is a
# space-separated group of interchangeable words.

_SYNONYM_DATA: list[str] = [
    # ── Science ─────────────────────────────────────────────────
    "hypothesis theory conjecture proposition thesis postulate",
    "experiment test trial study investigation inquiry",
    "observe watch monitor examine inspect scrutinise",
    "analyse analyze examine study investigate scrutinize",
    "discover find uncover reveal detect identify",
    "prove demonstrate verify confirm validate substantiate",
    "atom particle molecule element nucleus",
    "energy power force vigour vigor",
    "evolve develop advance progress mature grow",
    "measure quantify gauge assess evaluate calibrate",
    # ── Technology ──────────────────────────────────────────────
    "computer machine processor device workstation server",
    "program software application app code script",
    "internet web network cyberspace net online",
    "data information records facts dataset",
    "algorithm procedure method process routine technique",
    "database repository datastore archive warehouse",
    "bug defect error fault glitch flaw malfunction",
    "encrypt encode cipher scramble obfuscate protect",
    "download fetch retrieve pull obtain acquire",
    "upload send transmit push publish deploy",
    # ── Law ─────────────────────────────────────────────────────
    "law legislation statute regulation rule ordinance act",
    "judge justice magistrate arbitrator adjudicator referee",
    "lawyer attorney counsel advocate solicitor barrister",
    "crime offense violation infraction felony misdemeanor",
    "guilty culpable liable responsible blameworthy",
    "innocent blameless guiltless acquitted exonerated cleared",
    "evidence proof testimony exhibit documentation witness",
    "trial hearing proceeding litigation case prosecution",
    "sentence penalty punishment sanction verdict judgement",
    "contract agreement pact covenant treaty accord",
    # ── Medicine ────────────────────────────────────────────────
    "doctor physician practitioner medic clinician surgeon",
    "patient invalid sufferer client subject",
    "disease illness sickness ailment condition malady disorder",
    "medicine drug medication remedy treatment pharmaceutical",
    "surgery operation procedure intervention incision",
    "hospital clinic infirmary facility centre center",
    "symptom sign indication manifestation marker signal",
    "diagnosis assessment evaluation prognosis analysis",
    "cure heal treat remedy restore recover",
    "pain ache soreness discomfort agony suffering torment",
    # ── Economics ───────────────────────────────────────────────
    "money cash currency funds capital wealth finance",
    "buy purchase acquire procure obtain order",
    "sell trade market vend retail distribute",
    "price cost value worth expense charge fee",
    "profit gain earnings revenue income return yield",
    "loss deficit shortfall setback decline downturn",
    "bank institution lender treasury reserve",
    "tax levy duty tariff excise toll",
    "debt liability obligation loan mortgage arrears",
    "invest fund sponsor bankroll underwrite finance",
    # ── Emotions ────────────────────────────────────────────────
    "happy glad pleased content joyful cheerful delighted elated",
    "sad unhappy sorrowful melancholy gloomy dejected mournful",
    "angry furious enraged irate livid wrathful incensed hostile",
    "afraid scared frightened terrified fearful anxious nervous",
    "brave courageous bold valiant fearless daring heroic gallant",
    "calm peaceful serene tranquil placid composed relaxed",
    "excited thrilled enthusiastic eager elated exhilarated keen",
    "tired exhausted fatigued weary drained spent depleted",
    "confused puzzled bewildered perplexed baffled mystified",
    "proud dignified honoured honored gratified satisfied",
    # ── Actions ─────────────────────────────────────────────────
    "run execute operate perform accomplish carry",
    "create make build construct generate produce craft",
    "delete remove erase eliminate destroy discard purge",
    "change modify alter adjust transform revise amend",
    "find search locate discover detect uncover pinpoint",
    "send transmit dispatch deliver forward relay ship",
    "receive get obtain acquire accept collect gather",
    "start begin initiate launch commence activate trigger",
    "stop end halt cease terminate discontinue finish",
    "move shift transfer relocate transport migrate displace",
    # ── Descriptions ────────────────────────────────────────────
    "big large huge enormous massive immense vast giant colossal",
    "small tiny little minute miniature diminutive petite compact",
    "fast quick rapid swift speedy hasty brisk prompt",
    "slow sluggish gradual leisurely unhurried plodding languid",
    "good excellent great fine superb outstanding splendid magnificent",
    "bad poor terrible awful dreadful horrible atrocious abysmal",
    "beautiful pretty lovely gorgeous stunning attractive exquisite",
    "ugly hideous unsightly grotesque repulsive unattractive homely",
    "strong powerful mighty robust sturdy tough forceful potent",
    "weak feeble frail fragile delicate flimsy vulnerable faint",
    # ── Military / Conflict ─────────────────────────────────────
    "war conflict battle combat warfare hostility skirmish",
    "soldier warrior fighter combatant trooper veteran",
    "weapon arm armament munition ordnance arsenal",
    "attack assault offensive strike raid onslaught blitz",
    "defend protect guard shield fortify secure garrison",
    "retreat withdraw disengage flee evacuate retire regroup",
    "victory win triumph conquest success prevail",
    "defeat loss rout failure surrender capitulation",
    "army military forces troops legion regiment brigade",
    "peace ceasefire truce armistice accord detente reconciliation",
    # ── Politics ────────────────────────────────────────────────
    "government administration regime authority state governance",
    "leader chief head ruler commander president premier",
    "election vote ballot poll referendum plebiscite",
    "party faction coalition bloc movement caucus",
    "policy platform agenda programme initiative strategy",
    "democracy republic commonwealth federation union",
    "freedom liberty independence autonomy emancipation sovereignty",
    "power authority control dominion influence command supremacy",
    "citizen national resident subject inhabitant denizen",
    "revolution uprising revolt rebellion insurrection coup mutiny",
    # ── Geography ───────────────────────────────────────────────
    "country nation state land territory realm dominion",
    "city town municipality metropolis settlement borough",
    "mountain peak summit hill ridge highland plateau",
    "river stream creek brook waterway tributary channel",
    "ocean sea waters maritime nautical marine",
    "forest woods woodland jungle grove thicket copse",
    "desert wasteland barren arid dryland steppe",
    "island isle atoll archipelago islet cay",
    "valley gorge canyon ravine glen basin hollow",
    "lake pond reservoir lagoon pool loch",
    # ── Communication ───────────────────────────────────────────
    "say tell speak state declare announce utter voice proclaim",
    "write compose author draft pen scribe inscribe",
    "ask question inquire query request interrogate probe",
    "answer reply respond retort counter rejoin",
    "explain clarify elucidate elaborate expound illustrate",
    "understand comprehend grasp fathom perceive appreciate",
    "agree concur consent approve accept endorse ratify",
    "disagree object protest oppose dissent dispute contest",
    "argue debate discuss contend dispute deliberate",
    "teach instruct educate train coach tutor mentor",
    # ── Nature / Environment ────────────────────────────────────
    "animal creature beast organism fauna wildlife",
    "plant flora vegetation greenery botanical herb shrub",
    "weather climate atmosphere conditions forecast",
    "earth ground soil dirt terrain surface land",
    "fire flame blaze inferno combustion conflagration",
    "water liquid fluid aqua moisture hydrate",
    "light illumination brightness radiance luminosity glow shine",
    "dark darkness shadow shade gloom obscurity murk",
    "wind breeze gale gust draft tempest cyclone",
    "rain precipitation downpour shower drizzle deluge torrent",
    # ── Common vocabulary ───────────────────────────────────────
    "cat feline kitty tabby tomcat",
    "dog canine hound puppy mutt",
    "home house residence dwelling abode domicile",
    "food meal nourishment sustenance cuisine fare",
    "child kid youngster juvenile minor youth toddler",
    "man male gentleman fellow guy bloke",
    "woman female lady dame gal",
    "friend companion ally comrade mate buddy pal",
    "enemy foe adversary opponent rival antagonist nemesis",
    "smart intelligent clever bright brilliant sharp witty",
    "stupid foolish dumb idiotic silly senseless",
    "old ancient aged elderly vintage mature antique",
    "young youthful juvenile fresh immature adolescent",
    "rich wealthy affluent prosperous opulent moneyed",
    "poor impoverished destitute needy penniless indigent",
    "walk stroll amble saunter stride hike trek",
    "run sprint jog dash race gallop rush hurry",
    "important significant crucial vital essential critical key",
    "dangerous hazardous risky perilous unsafe treacherous",
    "safe secure protected sheltered guarded",
    "clean neat tidy spotless pristine immaculate",
    "dirty filthy grimy soiled unclean muddy",
    "empty vacant hollow bare void blank",
    "full complete filled packed loaded brimming",
    "correct right accurate precise exact proper",
    "wrong incorrect mistaken erroneous inaccurate faulty",
    "easy simple straightforward effortless uncomplicated",
    "hard difficult challenging tough arduous strenuous",
    "help assist aid support facilitate bolster",
    "problem issue trouble difficulty obstacle challenge hurdle",
    "answer solution response resolution reply",
]

_HYPERNYM_DATA: dict[str, str] = {
    "dog": "animal", "cat": "animal", "bird": "animal",
    "fish": "animal", "horse": "animal", "whale": "animal",
    "apple": "fruit", "banana": "fruit", "orange": "fruit",
    "grape": "fruit", "peach": "fruit", "mango": "fruit",
    "car": "vehicle", "bus": "vehicle", "truck": "vehicle",
    "bicycle": "vehicle", "motorcycle": "vehicle", "train": "vehicle",
    "python": "language", "java": "language", "rust": "language",
    "oak": "tree", "pine": "tree", "maple": "tree",
    "gold": "metal", "silver": "metal", "iron": "metal",
    "doctor": "profession", "lawyer": "profession", "teacher": "profession",
    "soccer": "sport", "tennis": "sport", "basketball": "sport",
    "rifle": "weapon", "sword": "weapon", "cannon": "weapon",
    "dollar": "currency", "euro": "currency", "yen": "currency",
    "earth": "planet", "mars": "planet", "venus": "planet",
    "hydrogen": "element", "oxygen": "element", "carbon": "element",
}

_RELATED_DATA: dict[str, list[str]] = {
    "car": ["road", "drive", "engine", "wheel", "fuel", "highway"],
    "computer": ["keyboard", "monitor", "software", "internet", "code"],
    "hospital": ["doctor", "nurse", "patient", "medicine", "surgery"],
    "school": ["teacher", "student", "classroom", "education", "learn"],
    "ocean": ["wave", "fish", "coral", "tide", "shore", "depth"],
    "forest": ["tree", "wildlife", "leaf", "soil", "canopy", "trail"],
    "city": ["building", "road", "traffic", "population", "urban"],
    "war": ["soldier", "weapon", "strategy", "casualty", "territory"],
    "election": ["candidate", "voter", "campaign", "debate", "ballot"],
    "economy": ["market", "trade", "growth", "inflation", "employment"],
    "music": ["rhythm", "melody", "harmony", "instrument", "composer"],
    "space": ["star", "galaxy", "orbit", "astronaut", "rocket"],
}


class ConceptNetwork:
    """Lightweight synonym and concept relationship network.

    Pre-built with 120+ core synonym groups and expandable at runtime
    from conversation context.
    """

    def __init__(self) -> None:
        self._synonyms: dict[str, set[str]] = {}
        self._hypernyms: dict[str, set[str]] = {}
        self._related: dict[str, set[str]] = {}
        self._load_core_concepts()

    # -- Bootstrap -------------------------------------------------------

    def _load_core_concepts(self) -> None:
        """Load core synonym groups, hypernyms, and related terms."""
        stemmer = _PorterStemmer()

        for group_str in _SYNONYM_DATA:
            words = set(group_str.split())
            stems = {stemmer.stem(w) for w in words}
            all_forms = words | stems
            for form in all_forms:
                self._synonyms.setdefault(form, set()).update(all_forms - {form})

        for child, parent in _HYPERNYM_DATA.items():
            self._hypernyms.setdefault(child, set()).add(parent)
            c_stem = stemmer.stem(child)
            if c_stem != child:
                self._hypernyms.setdefault(c_stem, set()).add(parent)

        for word, related_list in _RELATED_DATA.items():
            self._related.setdefault(word, set()).update(related_list)
            w_stem = stemmer.stem(word)
            if w_stem != word:
                self._related.setdefault(w_stem, set()).update(related_list)

    # -- Queries ---------------------------------------------------------

    _STEM_SUFFIXES = ("li", "i", "er", "est", "ment", "ness")

    def synonyms(self, word: str) -> set[str]:
        """Return the synonym set for *word* (empty set if unknown).

        Falls back to truncating common stem endings (e.g. ``quickli``
        resolves via ``quick``) when an exact key isn't found.
        """
        result = self._synonyms.get(word)
        if result is not None:
            return set(result)
        for sfx in self._STEM_SUFFIXES:
            if word.endswith(sfx) and len(word) > len(sfx) + 2:
                truncated = word[: -len(sfx)]
                result = self._synonyms.get(truncated)
                if result is not None:
                    return set(result)
        return set()

    def expand_query(self, tokens: list[str]) -> list[str]:
        """Expand *tokens* with synonyms for better recall.

        Preserves original token order; appended synonyms are deduplicated.
        """
        seen: set[str] = set()
        expanded: list[str] = []
        for token in tokens:
            if token not in seen:
                seen.add(token)
                expanded.append(token)
            for syn in sorted(self._synonyms.get(token, set())):
                if syn not in seen:
                    seen.add(syn)
                    expanded.append(syn)
        return expanded

    def similarity(self, word_a: str, word_b: str) -> float:
        """Word-level similarity (0.0–1.0) via synonym/hypernym distance."""
        if word_a == word_b:
            return 1.0
        syns_a = self.synonyms(word_a)
        if word_b in syns_a:
            return 0.9
        syns_b = self.synonyms(word_b)
        if syns_a & syns_b:
            return 0.7
        hyp_a = self._hypernyms.get(word_a, set())
        hyp_b = self._hypernyms.get(word_b, set())
        if word_b in hyp_a or word_a in hyp_b:
            return 0.6
        if hyp_a & hyp_b:
            return 0.4
        rel_a = self._related.get(word_a, set())
        if word_b in rel_a:
            return 0.3
        rel_b = self._related.get(word_b, set())
        if word_a in rel_b:
            return 0.3
        return 0.0

    # -- Mutations -------------------------------------------------------

    def add_synonym(self, word_a: str, word_b: str) -> None:
        """Register *word_a* and *word_b* as synonyms of each other."""
        self._synonyms.setdefault(word_a, set()).add(word_b)
        self._synonyms.setdefault(word_b, set()).add(word_a)

    def add_hypernym(self, word: str, hypernym: str) -> None:
        """Record that *word* IS-A *hypernym*."""
        self._hypernyms.setdefault(word, set()).add(hypernym)


# ═══════════════════════════════════════════════════════════════════════════
# Semantic Engine — unified API
# ═══════════════════════════════════════════════════════════════════════════

class SemanticEngine:
    """Unified semantic understanding engine for NRS.

    Replaces all keyword matching throughout the system with real
    semantic similarity.  Combines stemmed token overlap, synonym
    expansion, TF-based cosine, and n-gram matching into a single
    normalised score.
    """

    def __init__(self) -> None:
        self._tfidf = TFIDFEngine()
        self._bm25 = BM25Engine()
        self._concepts = ConceptNetwork()
        self._processor = TextProcessor()

    # -- Core similarity -------------------------------------------------

    def similarity(self, text_a: str, text_b: str) -> float:
        """Semantic similarity between two texts (0.0–1.0).

        Combines:
        - Token overlap with stemming  (Jaccard)
        - Synonym expansion overlap
        - TF-weighted cosine similarity
        - Soft concept overlap (pairwise word-level concept similarity)
        - Bigram overlap for phrase matching
        """
        tokens_a = self._processor.normalize(text_a)
        tokens_b = self._processor.normalize(text_b)

        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0

        set_a, set_b = set(tokens_a), set(tokens_b)

        # 1. Stemmed Jaccard
        union = set_a | set_b
        jaccard = len(set_a & set_b) / len(union) if union else 0.0

        # 2. Synonym-expanded Jaccard
        exp_a = set(self._concepts.expand_query(tokens_a))
        exp_b = set(self._concepts.expand_query(tokens_b))
        exp_union = exp_a | exp_b
        syn_jaccard = len(exp_a & exp_b) / len(exp_union) if exp_union else 0.0

        # 3. TF-weighted cosine (no IDF — works without a corpus)
        len_a, len_b = len(tokens_a), len(tokens_b)
        tf_a = {t: c / len_a for t, c in Counter(tokens_a).items()}
        tf_b = {t: c / len_b for t, c in Counter(tokens_b).items()}
        tf_cos = TFIDFEngine._cosine(tf_a, tf_b)

        # 4. Soft concept overlap — average best-match concept similarity
        #    between every token pair (catches synonym/hypernym links that
        #    don't appear in the expanded Jaccard)
        soft_scores: list[float] = []
        for ta in set_a:
            best = max(
                (self._concepts.similarity(ta, tb) for tb in set_b),
                default=0.0,
            )
            soft_scores.append(best)
        for tb in set_b:
            best = max(
                (self._concepts.similarity(tb, ta) for ta in set_a),
                default=0.0,
            )
            soft_scores.append(best)
        soft_sim = sum(soft_scores) / len(soft_scores) if soft_scores else 0.0

        # 5. Bigram overlap
        bg_a = set(self._processor.extract_ngrams(tokens_a, 2))
        bg_b = set(self._processor.extract_ngrams(tokens_b, 2))
        bg_union = bg_a | bg_b
        bigram_sim = len(bg_a & bg_b) / len(bg_union) if bg_union else 0.0

        score = (
            0.20 * jaccard
            + 0.20 * syn_jaccard
            + 0.15 * tf_cos
            + 0.35 * soft_sim
            + 0.10 * bigram_sim
        )
        return max(0.0, min(1.0, score))

    # -- Retrieval -------------------------------------------------------

    def best_match(
        self,
        query: str,
        candidates: list[str],
        top_k: int = 5,
    ) -> list[tuple[str, float, int]]:
        """Find best matching candidates for *query*.

        Returns ``(text, score, original_index)`` tuples sorted by score.
        """
        scored: list[tuple[str, float, int]] = []
        for idx, candidate in enumerate(candidates):
            score = self.similarity(query, candidate)
            scored.append((candidate, score, idx))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def is_relevant(self, text: str, query: str, threshold: float = 0.15) -> bool:
        """Quick relevance check — is *text* relevant to *query*?"""
        return self.similarity(text, query) >= threshold

    # -- Analysis --------------------------------------------------------

    def extract_key_concepts(self, text: str) -> list[tuple[str, float]]:
        """Extract key concepts with importance scores.

        Uses frequency × rarity × specificity heuristic (no background
        corpus required).
        """
        tokens = self._processor.normalize(text)
        if not tokens:
            return []
        tf = Counter(tokens)
        total = len(tokens)
        unique = len(tf)

        scores: dict[str, float] = {}
        for term, count in tf.items():
            freq = count / total
            rarity = math.log(1.0 + unique / count)
            specificity = min(len(term) / 6.0, 1.5)
            scores[term] = freq * rarity * specificity

        max_s = max(scores.values()) if scores else 1.0
        result = [(t, s / max_s) for t, s in scores.items()]
        result.sort(key=lambda x: x[1], reverse=True)
        return result

    # -- Clustering ------------------------------------------------------

    def cluster_by_topic(
        self,
        texts: list[str],
        n_clusters: int = 5,
    ) -> dict[int, list[int]]:
        """Simple topic clustering via k-medoids on pairwise similarity.

        Returns ``{cluster_id: [text_indices]}``.
        """
        n = len(texts)
        if n == 0:
            return {}
        n_clusters = min(n_clusters, n)
        if n_clusters <= 1:
            return {0: list(range(n))}

        # Pairwise similarity matrix (upper-triangle, symmetric)
        sim: dict[tuple[int, int], float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                s = self.similarity(texts[i], texts[j])
                sim[(i, j)] = s
                sim[(j, i)] = s

        def _sim(a: int, b: int) -> float:
            if a == b:
                return 1.0
            return sim.get((a, b), 0.0)

        # Greedy max-min medoid initialisation
        medoids: list[int] = [0]
        medoid_set: set[int] = {0}
        for _ in range(1, n_clusters):
            best_idx = -1
            lowest_nearest = float("inf")
            for i in range(n):
                if i in medoid_set:
                    continue
                nearest = max(_sim(i, m) for m in medoids)
                if nearest < lowest_nearest:
                    lowest_nearest = nearest
                    best_idx = i
            if best_idx < 0:
                break
            medoids.append(best_idx)
            medoid_set.add(best_idx)

        # Assign each text to its most-similar medoid
        clusters: dict[int, list[int]] = defaultdict(list)
        for i in range(n):
            best_c = 0
            best_s = -1.0
            for c, m in enumerate(medoids):
                s = _sim(i, m)
                if s > best_s:
                    best_s = s
                    best_c = c
            clusters[best_c].append(i)
        return dict(clusters)

    # -- Query expansion -------------------------------------------------

    def expand_query(self, query: str) -> str:
        """Expand *query* with synonyms for better retrieval."""
        tokens = self._processor.normalize(query)
        expanded = self._concepts.expand_query(tokens)
        return " ".join(expanded)

    # -- Introspection ---------------------------------------------------

    @property
    def stats(self) -> dict[str, Any]:
        """Engine statistics for monitoring and debugging."""
        return {
            "tfidf_documents": len(self._tfidf._documents),
            "bm25_documents": len(self._bm25._documents),
            "concept_synonym_keys": len(self._concepts._synonyms),
            "concept_synonym_pairs": sum(
                len(v) for v in self._concepts._synonyms.values()
            ),
            "concept_hypernyms": sum(
                len(v) for v in self._concepts._hypernyms.values()
            ),
            "concept_related": sum(
                len(v) for v in self._concepts._related.values()
            ),
            "stop_words": len(_STOP_WORDS),
        }

    @property
    def tfidf(self) -> TFIDFEngine:
        """Direct access to the TF-IDF sub-engine."""
        return self._tfidf

    @property
    def bm25(self) -> BM25Engine:
        """Direct access to the BM25 sub-engine."""
        return self._bm25

    @property
    def concepts(self) -> ConceptNetwork:
        """Direct access to the concept network."""
        return self._concepts

    @property
    def processor(self) -> TextProcessor:
        """Direct access to the text processor."""
        return self._processor


__all__ = [
    "TextProcessor",
    "TFIDFEngine",
    "BM25Engine",
    "ConceptNetwork",
    "SemanticEngine",
]
