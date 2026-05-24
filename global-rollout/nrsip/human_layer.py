"""Human-brain layer — the things a real person does between hearing a
question and saying an answer that current LLMs don't.

This module is intentionally framework-agnostic and stateless except
for the per-session ``_arc_state`` dict; it is imported by
``services/nrs-worker/main.py`` and called both pre-fast-path
(register detection, arc tracking) and post-fast-path / post-engine
(mode framing, hedge calibration, callbacks, self-correction).

The pieces, in order of how they fire on a turn:

1. ``detect_register`` — looks at the user's current message and
   recent history and infers a small bag of register signals:
   formality, length-preference, emoji density, profanity, hedging
   style. Cheap regex + token counts; no model call.
2. ``arc_update`` — pushes the turn's sentiment into a per-session
   running state (``steady`` / ``venting`` / ``recovering``) so
   later fast-paths can react to the trajectory, not just the latest
   line.
3. ``frame_for_mode`` — wraps a *factual* fast-path answer
   (capital, arithmetic, classic puzzle, etc.) in a delivery shell
   that varies by mode. Same fact, different lens. This is the fix
   for the "creative byte-identical to deterministic on facts"
   complaint surfaced by the mode probe.
4. ``calibrate_hedges`` — converts a numeric hallucination/confidence
   score into natural-language hedges. Confident answers get hedges
   stripped; low-confidence answers gain "I think" / "I'm not 100%
   sure but" prefixes that match the math.
5. ``weave_callback`` — when the response is conversational and
   recent history has a substantive noun the user hasn't referenced
   in the latest turn, occasionally drops a "earlier you mentioned
   X — does this connect?" hook. Probabilistic, mode-weighted (more
   likely in ``hybrid``/``creative`` than ``deterministic``).
6. ``maybe_self_correct`` — if the LATEST user turn is a
   contradiction cue (\"that's wrong\", \"actually no\", \"you got
   that backwards\") and the prior assistant turn was a confident
   factual claim, returns a self-correction stub instead of
   doubling down.
7. ``mirror_register`` — final pass that nudges the response to
   match the detected register: shortens if the user is terse,
   strips emoji if the user used none, drops one casual contraction
   if the user wrote formally, etc.

Everything degrades gracefully — if any individual hook raises, the
caller logs and continues with the unmodified response.

Design constraints:
* No external model calls. Every transform is regex + simple token
  ops + small lookup tables. The point is to be cheap enough to run
  on every single turn without budget impact.
* Pure functions where possible. The only mutable state is
  ``_arc_state`` keyed by ``session_id`` with bounded growth.
* Mode-aware throughout. Deterministic mode gets the *least*
  variability (clinical, no callbacks, no curiosity hooks). Creative
  mode gets the most. Hybrid sits in the middle.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ─── Register detection ────────────────────────────────────────────────────


@dataclass
class Register:
    """Compact per-turn register profile of the human user."""

    formality: str = "neutral"          # casual / neutral / formal
    length_pref: str = "neutral"        # terse / neutral / verbose
    uses_emoji: bool = False
    uses_profanity: bool = False
    hedging: str = "neutral"            # confident / neutral / hedging
    avg_word_len: float = 0.0
    sample_size: int = 0


_FORMAL_HINTS = re.compile(
    r"\b(?:could|would|please|thank you|kindly|appreciate|"
    r"hereby|therefore|nonetheless|furthermore|regarding)\b",
    re.IGNORECASE,
)

_CASUAL_HINTS = re.compile(
    r"\b(?:gonna|wanna|kinda|yeah|nah|lol|lmao|tbh|imo|imho|"
    r"yo|sup|wassup|ya|y'all|dunno|cuz|bc|rn|fr|ngl|smh)\b",
    re.IGNORECASE,
)

_HEDGE_WORDS = re.compile(
    r"\b(?:maybe|might|perhaps|i think|i guess|i suppose|kinda|sort of|"
    r"sorta|i'm not sure|not sure|possibly|probably)\b",
    re.IGNORECASE,
)

_CONFIDENT_WORDS = re.compile(
    r"\b(?:definitely|certainly|obviously|clearly|absolutely|"
    r"without a doubt|for sure|exactly|precisely)\b",
    re.IGNORECASE,
)

_PROFANITY = re.compile(
    r"\b(?:fuck|shit|damn|hell|crap|bullsh\*?t|wtf|stfu|"
    r"goddamn|asshole|bitch)\b",
    re.IGNORECASE,
)

_EMOJI_RE = re.compile(
    "["  # very small fast-path emoji range; full unicode coverage isn't needed
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "]",
    flags=re.UNICODE,
)


def detect_register(
    current: str,
    recent_user_turns: Optional[Iterable[str]] = None,
) -> Register:
    """Infer the user's register from the latest message + a short
    look-back over their previous turns. Pure regex + counts."""
    samples: List[str] = [current or ""]
    if recent_user_turns:
        samples.extend(t for t in list(recent_user_turns)[-3:] if t)

    blob = " ".join(samples).strip()
    if not blob:
        return Register()

    words = blob.split()
    n = max(1, len(words))
    avg_word_len = sum(len(w.strip(".,!?;:")) for w in words) / n

    formal_hits = len(_FORMAL_HINTS.findall(blob))
    casual_hits = len(_CASUAL_HINTS.findall(blob))
    hedge_hits = len(_HEDGE_WORDS.findall(blob))
    confident_hits = len(_CONFIDENT_WORDS.findall(blob))
    emoji_hits = len(_EMOJI_RE.findall(blob))
    profanity_hits = len(_PROFANITY.findall(blob))

    if casual_hits > formal_hits and casual_hits >= 1:
        formality = "casual"
    elif formal_hits >= 2 or (formal_hits >= 1 and avg_word_len >= 5.5):
        formality = "formal"
    else:
        formality = "neutral"

    cur_words = (current or "").split()
    if len(cur_words) <= 6:
        length_pref = "terse"
    elif len(cur_words) >= 35:
        length_pref = "verbose"
    else:
        length_pref = "neutral"

    if hedge_hits > confident_hits and hedge_hits >= 1:
        hedging = "hedging"
    elif confident_hits >= 1:
        hedging = "confident"
    else:
        hedging = "neutral"

    return Register(
        formality=formality,
        length_pref=length_pref,
        uses_emoji=emoji_hits >= 1,
        uses_profanity=profanity_hits >= 1,
        hedging=hedging,
        avg_word_len=avg_word_len,
        sample_size=len(samples),
    )


# ─── Emotional arc tracker (per session) ────────────────────────────────────


@dataclass
class ArcState:
    """Running emotional arc for a single conversation."""

    sentiment_window: List[float] = field(default_factory=list)  # bounded
    state: str = "steady"            # steady / venting / recovering
    turns_in_state: int = 0
    last_update: float = 0.0


_ARC_STATE: Dict[str, ArcState] = {}
_ARC_MAX_KEYS = 4096


_VENT_RE = re.compile(
    r"\b(?:hate|sucks|tired of|exhausted|burned out|burnt out|frustrated|"
    r"angry|pissed|stressed|overwhelm|overwhelmed|can'?t take|can'?t do this|"
    r"give up|done with|fed up|miserable|worst|terrible|awful)\b",
    re.IGNORECASE,
)

_RECOVER_RE = re.compile(
    r"\b(?:thanks|thank you|appreciate|that helps|got it|makes sense|"
    r"better|okay|ok\b|alright|fine|right,? thanks|will do|sounds good)\b",
    re.IGNORECASE,
)


def _score_turn_sentiment(text: str) -> float:
    """Crude per-turn sentiment in [-1, +1]. Negative = venting."""
    if not text:
        return 0.0
    vent_hits = len(_VENT_RE.findall(text))
    rec_hits = len(_RECOVER_RE.findall(text))
    raw = (rec_hits - vent_hits) / max(1, vent_hits + rec_hits + 1)
    return max(-1.0, min(1.0, raw))


def arc_update(session_id: Optional[str], user_text: str) -> ArcState:
    """Push a turn's sentiment into the session's running arc and
    return the updated state. No-op (returns a fresh ``ArcState``) if
    ``session_id`` is missing."""
    if not session_id:
        return ArcState()

    if len(_ARC_STATE) > _ARC_MAX_KEYS:
        # Evict oldest half by last_update timestamp. Cheap enough at
        # this cardinality and prevents unbounded growth on long-lived
        # workers.
        cutoff = sorted(s.last_update for s in _ARC_STATE.values())[len(_ARC_STATE) // 2]
        for k in [k for k, v in _ARC_STATE.items() if v.last_update <= cutoff]:
            _ARC_STATE.pop(k, None)

    arc = _ARC_STATE.setdefault(session_id, ArcState())
    arc.sentiment_window.append(_score_turn_sentiment(user_text))
    arc.sentiment_window = arc.sentiment_window[-6:]
    arc.last_update = time.time()

    avg = sum(arc.sentiment_window) / len(arc.sentiment_window)
    prev_state = arc.state
    if avg <= -0.25:
        new_state = "venting"
    elif avg >= 0.25 and prev_state == "venting":
        new_state = "recovering"
    elif avg >= 0.15:
        new_state = "steady"
    else:
        new_state = prev_state if prev_state != "venting" else "venting"

    if new_state == prev_state:
        arc.turns_in_state += 1
    else:
        arc.state = new_state
        arc.turns_in_state = 1
    return arc


def get_arc(session_id: Optional[str]) -> ArcState:
    if not session_id:
        return ArcState()
    return _ARC_STATE.get(session_id, ArcState())


# ─── Mode-aware framing for factual fast-paths ─────────────────────────────


_FACT_LENS_OPENERS = {
    "deterministic": [""],
    "hybrid": [
        "Quick one — ",
        "Short answer: ",
        "Here you go: ",
    ],
    "creative": [
        "Worth saying out loud — ",
        "Here's the part most people skip: ",
        "Plain version: ",
        "OK so — ",
        "The fast answer: ",
    ],
}


def frame_for_mode(answer: str, *, mode: str, seed: str = "") -> str:
    """Wrap a factual fast-path answer in a delivery shell that varies
    by mode.

    * ``deterministic`` returns the answer untouched (single-opener bank
      is the empty string), so identical prompts stay byte-identical
      across runs.
    * ``hybrid`` picks a stable lens prefix from a small bank, seeded by
      ``seed``. Same seed → same prefix.
    * ``creative`` picks a fresh lens prefix on every call by mixing
      ``secrets.token_bytes`` into the seed. The user-visible meaning of
      "creative mode" is variance, so factual answers get a different
      framing each time.
    """
    if not answer:
        return answer
    bank = _FACT_LENS_OPENERS.get(mode, _FACT_LENS_OPENERS["deterministic"])
    if not bank:
        return answer
    if len(bank) == 1:
        return bank[0] + answer
    import hashlib
    import secrets as _sec
    effective_seed = seed or answer
    if mode == "creative":
        effective_seed = f"{effective_seed}|{_sec.token_hex(8)}"
    idx = int(hashlib.sha256(effective_seed.encode("utf-8")).hexdigest(), 16) % len(bank)
    prefix = bank[idx]
    if not prefix:
        return answer
    if answer[0].isalpha():
        return prefix + answer[0].lower() + answer[1:]
    return prefix + answer


# ─── Calibrated confidence lexicalization ──────────────────────────────────


_HEDGE_PREFIXES = (
    "i think", "i believe", "i'd say", "i'm pretty sure",
    "i'm not 100% sure", "from what i know",
)

_HEDGE_INSERTS = {
    "low_confidence": "I'm not 100% sure on this, but ",
    "mid_confidence": "I think ",
    "high_confidence": "",
}


def _band_from_h_score(h_score: Optional[float]) -> str:
    """Bucket the hallucination score into an actionable band.

    Convention: ``h_score`` ∈ [0, 1] where 0 = high confidence,
    1 = low confidence. Falls back to ``high_confidence`` if unknown
    (the existing fast-paths *are* high confidence — we don't want
    to spuriously hedge them)."""
    if h_score is None:
        return "high_confidence"
    try:
        h = float(h_score)
    except (TypeError, ValueError):
        return "high_confidence"
    if h >= 0.55:
        return "low_confidence"
    if h >= 0.25:
        return "mid_confidence"
    return "high_confidence"


def calibrate_hedges(
    answer: str,
    *,
    h_score: Optional[float] = None,
    mode: str = "hybrid",
) -> str:
    """Adjust hedges in ``answer`` so they match the real confidence.

    * High confidence (h_score ≤ 0.25): strip leading hedges so the
      assistant doesn't spuriously second-guess facts it's sure about.
    * Mid confidence: leave as-is OR insert a soft "I think" if the
      answer leads with a bare assertion.
    * Low confidence: insert "I'm not 100% sure on this, but" if the
      answer doesn't already self-flag.

    Deterministic mode never inserts hedges — it's reserved for
    declarative factual replies that are already calibrated by the
    fast-path. We *do* still strip spurious hedges in deterministic
    mode if the score says we're confident.
    """
    if not answer:
        return answer
    band = _band_from_h_score(h_score)
    stripped = answer.lstrip()
    leading_lc = stripped[:60].lower()

    already_hedged = any(leading_lc.startswith(h) for h in _HEDGE_PREFIXES)

    if band == "high_confidence" and already_hedged:
        # Strip the leading hedge clause up to the first comma or "but".
        m = re.match(
            r"^(?:i think|i believe|i'd say|i'm pretty sure|"
            r"i'm not 100% sure(?:,| on this(?:,| but))?|from what i know)"
            r"[,:]?\s*(but\s+)?",
            leading_lc,
        )
        if m:
            cut = m.end()
            rest = stripped[cut:].lstrip()
            if rest:
                return rest[0].upper() + rest[1:] if rest[0].isalpha() else rest
        return answer

    if mode == "deterministic":
        return answer

    if band == "low_confidence" and not already_hedged:
        insert = _HEDGE_INSERTS["low_confidence"]
        return insert + (stripped[0].lower() + stripped[1:] if stripped[0].isalpha() else stripped)

    if band == "mid_confidence" and not already_hedged and len(answer) < 280:
        # Only add "I think" to short answers — long compositions
        # already have natural calibration baked in.
        insert = _HEDGE_INSERTS["mid_confidence"]
        return insert + (stripped[0].lower() + stripped[1:] if stripped[0].isalpha() else stripped)

    return answer


# ─── Working-memory digest + callback weaver ───────────────────────────────


_NOUN_STOPWORDS = frozenset({
    "the", "and", "but", "for", "this", "that", "with", "from", "have",
    "you", "your", "what", "when", "where", "how", "why", "who", "i",
    "me", "my", "we", "us", "our", "they", "them", "their", "it", "its",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "a", "an", "of", "to", "in", "on", "at", "by", "or", "if", "as",
    "so", "no", "not", "yes", "yeah", "ok", "okay", "thanks", "thank",
    "really", "just", "very", "much", "more", "less", "some", "any",
    "would", "could", "should", "will", "can", "may", "might", "ll",
    "re", "ve", "don", "didn", "wasn", "isn", "doesn", "won", "shouldn",
    "couldn", "wouldn", "ain", "ll", "s",
})

_NOUN_RE = re.compile(r"[A-Za-z][A-Za-z'-]{3,}")


def working_memory_digest(history: Optional[List[Dict[str, str]]]) -> Dict[str, Any]:
    """Compress recent history into a small bag the fast-paths can
    read cheaply.

    Returns:
      * ``last_assistant`` — most-recent assistant message
      * ``last_user``      — most-recent user message
      * ``anchors``        — top-5 substantive nouns over the last 6
        turns, **recency-weighted** so a noun the user said last turn
        ranks above a noun mentioned 5 turns ago. Score:

            score(noun) = sum_over_occurrences(0.5 ** turns_ago)

        i.e. each turn back halves the contribution. This makes
        ``weave_callback`` and the anaphora resolver prefer the
        currently-relevant topic without ignoring older threads
        entirely.
      * ``ranked``         — the same nouns + scores, useful for
        ``resolve_anaphora`` which needs to know "which noun is most
        likely the antecedent of 'it'?"
      * ``turn_count``     — total history length (not just the
        windowed view).
    """
    if not history:
        return {
            "last_assistant": "",
            "last_user": "",
            "anchors": [],
            "ranked": [],
            "turn_count": 0,
        }

    recent = history[-6:]
    last_assistant = ""
    last_user = ""
    for h in reversed(recent):
        if not last_assistant and h.get("role") == "assistant":
            last_assistant = h.get("content", "") or ""
        elif not last_user and h.get("role") == "user":
            last_user = h.get("content", "") or ""
        if last_assistant and last_user:
            break

    # Recency-weighted scoring: index in `recent` is 0 (oldest in
    # window) .. len(recent)-1 (newest). turns_ago = (newest - i).
    n = len(recent)
    scores: Dict[str, float] = {}
    for i, h in enumerate(recent):
        text = (h.get("content") or "").lower()
        turns_ago = (n - 1) - i
        weight = 0.5 ** turns_ago  # 1.0 newest, 0.5 prior, 0.25 …
        for w in _NOUN_RE.findall(text):
            wl = w.lower()
            if wl in _NOUN_STOPWORDS or len(wl) < 4:
                continue
            scores[wl] = scores.get(wl, 0.0) + weight

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    anchors = [w for w, _ in ranked[:5]]
    return {
        "last_assistant": last_assistant,
        "last_user": last_user,
        "anchors": anchors,
        "ranked": ranked[:8],
        "turn_count": len(history),
    }


_CALLBACK_PROB = {"deterministic": 0.0, "hybrid": 0.30, "creative": 0.65}


def weave_callback(
    answer: str,
    *,
    digest: Dict[str, Any],
    current_query: str,
    mode: str,
    seed: str,
) -> str:
    """Occasionally append a short ``earlier you mentioned X — does this
    connect?``-style hook when the conversation has substantive anchors
    that the current turn hasn't reused.

    Probabilistic, deterministic-given-seed, mode-weighted (0% in
    deterministic mode by design)."""
    if not answer or not digest:
        return answer
    p = _CALLBACK_PROB.get(mode, 0.0)
    if p <= 0:
        return answer
    anchors: List[str] = digest.get("anchors", []) or []
    if not anchors:
        return answer

    cur = (current_query or "").lower()
    fresh = [a for a in anchors if a not in cur and a not in answer.lower()]
    if not fresh:
        return answer

    import hashlib
    seed_hash = int(hashlib.sha256((seed + "|cb").encode("utf-8")).hexdigest(), 16)
    if (seed_hash % 100) >= int(p * 100):
        return answer
    pick = fresh[seed_hash % len(fresh)]
    if len(answer) > 800:
        return answer
    return f"{answer.rstrip()}\n\n(You mentioned {pick} earlier — want me to connect that to this?)"


# ─── Self-correction detection ─────────────────────────────────────────────


_CONTRADICTION_RE = re.compile(
    r"(?:^\s*no\b|that'?s\s+wrong|that'?s\s+not\s+right|"
    r"that'?s\s+incorrect|you'?re\s+wrong|^\s*wrong\b|"
    r"actually[,.\s]+(?:no|wrong|that'?s\s+wrong|you'?re\s+wrong)|"
    r"you\s+got\s+that\s+(?:backwards|wrong)|"
    r"that'?s\s+backwards|^\s*incorrect\b|^\s*nope\b)",
    re.IGNORECASE,
)

_CONFIDENT_CLAIM_RE = re.compile(
    r"\b(?:is|are|was|were|equals|=)\b", re.IGNORECASE,
)


def maybe_self_correct(
    *,
    user_text: str,
    last_assistant: str,
) -> Optional[str]:
    """If the user's latest turn is a contradiction cue and our last
    answer made a confident factual claim, return a self-correction
    stub. The caller can then re-run the fast-path / engine with a
    fresh slate, prepending this stub to the new answer.

    Returns None if the conditions aren't met (most turns)."""
    if not user_text or not last_assistant:
        return None
    if not _CONTRADICTION_RE.search(user_text):
        return None
    if not _CONFIDENT_CLAIM_RE.search(last_assistant[:400]):
        return None
    return (
        "You're right — let me re-check that. I had it confidently "
        "but that doesn't mean I had it correctly."
    )


# ─── Goal carry-over (per-session goal slot) ───────────────────────────────


@dataclass
class GoalSlot:
    """Sticky per-conversation goal extracted from early user turns.

    The goal is the *user-stated thing they're trying to accomplish*
    — not the literal latest question. Persisting it lets later answers
    re-thread the original frame even when the immediate question
    drifts ("for the trip you're planning…")."""

    text: str = ""
    head_noun: str = ""
    set_at_turn: int = 0
    last_referenced_turn: int = 0


_GOAL_STATE: Dict[str, GoalSlot] = {}
_GOAL_MAX_KEYS = 4096

# Patterns that look like an explicit goal statement. Order matters —
# earlier patterns are checked first and capture richer context.
_GOAL_PATTERNS = (
    re.compile(r"\bi'?m\s+(?:planning|building|writing|designing|preparing)\s+(?:to\s+)?(?:a\s+|an\s+|the\s+)?(.{4,80})", re.IGNORECASE),
    re.compile(r"\bi\s+want\s+to\s+(.{4,80})", re.IGNORECASE),
    re.compile(r"\bi\s+need\s+(?:help\s+)?(?:to\s+|with\s+)?(.{4,80})", re.IGNORECASE),
    re.compile(r"\b(?:help\s+me|can\s+you\s+help\s+me)\s+(.{4,80})", re.IGNORECASE),
    re.compile(r"\bi'?m\s+trying\s+to\s+(.{4,80})", re.IGNORECASE),
    re.compile(r"\bi'?m\s+working\s+on\s+(.{4,80})", re.IGNORECASE),
    re.compile(r"\bgoal\s+is\s+to\s+(.{4,80})", re.IGNORECASE),
    re.compile(r"\bplanning\s+(?:a\s+|an\s+|the\s+)?(.{4,80})", re.IGNORECASE),
)


def _extract_goal_text(user_text: str) -> Optional[str]:
    """Return the substring after a goal-statement cue, or None."""
    if not user_text:
        return None
    for pat in _GOAL_PATTERNS:
        m = pat.search(user_text)
        if m:
            raw = m.group(1).strip()
            # Trim at the first sentence boundary so we don't capture a
            # whole paragraph.
            cut = re.split(r"[.!?]\s|\s—\s|\s-\s", raw, maxsplit=1)[0]
            cleaned = cut.strip(" ,;:")
            if 3 <= len(cleaned) <= 100:
                return cleaned
    return None


_TIME_NOUNS = frozenset({
    "month", "months", "week", "weeks", "year", "years", "day", "days",
    "hour", "hours", "minute", "minutes", "tomorrow", "yesterday",
    "today", "weekend", "evening", "morning", "afternoon", "night",
    "season", "spring", "summer", "fall", "autumn", "winter",
})


def _head_noun(goal_text: str) -> str:
    """Pick the most distinctive noun of a short goal phrase.

    Heuristic priority:
      1. A capitalised proper noun (e.g. "Iceland", "Patagonia").
      2. The longest non-time, non-stopword noun (e.g. "architecture"
         beats "design").
      3. Fallback: the last substantive noun-shaped token.
    Time nouns ("month", "week", "year") are deprioritised because
    "head noun = month" is almost never the actual subject of a goal."""
    if not goal_text:
        return ""
    raw = _NOUN_RE.findall(goal_text)
    proper = [
        w for w in raw
        if w[0].isupper() and w.lower() not in _NOUN_STOPWORDS
        and w.lower() not in _TIME_NOUNS and len(w) >= 4
    ]
    if proper:
        return proper[0].lower()
    candidates = [
        w.lower() for w in raw
        if w.lower() not in _NOUN_STOPWORDS
        and w.lower() not in _TIME_NOUNS
        and len(w) >= 4
    ]
    if not candidates:
        return ""
    candidates.sort(key=lambda w: (-len(w), w))
    return candidates[0]


def goal_update(
    session_id: Optional[str],
    user_text: str,
    *,
    turn_index: Optional[int] = None,
) -> Optional[GoalSlot]:
    """Update the per-session goal slot.

    * If no goal is set yet, scan ``user_text`` for a goal cue and set
      one. We only set it once per session — chasing every "I want to"
      would clobber the original frame.
    * If a goal is already set and ``user_text`` mentions its head
      noun, bump ``last_referenced_turn``."""
    if not session_id:
        return None
    if len(_GOAL_STATE) > _GOAL_MAX_KEYS:
        # Bounded eviction — drop half by recency.
        keys = sorted(
            _GOAL_STATE.items(),
            key=lambda kv: kv[1].last_referenced_turn,
        )
        for k, _ in keys[: len(_GOAL_STATE) // 2]:
            _GOAL_STATE.pop(k, None)

    slot = _GOAL_STATE.get(session_id)
    turn = turn_index if turn_index is not None else (slot.set_at_turn + 1 if slot else 1)

    if slot is None or not slot.text:
        text = _extract_goal_text(user_text)
        if not text:
            return slot
        slot = GoalSlot(
            text=text,
            head_noun=_head_noun(text),
            set_at_turn=turn,
            last_referenced_turn=turn,
        )
        _GOAL_STATE[session_id] = slot
        return slot

    if slot.head_noun and slot.head_noun in (user_text or "").lower():
        slot.last_referenced_turn = turn
    return slot


def get_goal(session_id: Optional[str]) -> Optional[GoalSlot]:
    if not session_id:
        return None
    slot = _GOAL_STATE.get(session_id)
    return slot if slot and slot.text else None


def derive_goal_from_history(
    history: Optional[List[Dict[str, str]]],
) -> Optional[GoalSlot]:
    """Stateless fallback: scan a history list for the earliest user
    turn that contains a goal cue. Used when the in-process goal
    cache isn't available (e.g. multi-replica workers where
    ``_GOAL_STATE`` isn't shared)."""
    if not history:
        return None
    for i, h in enumerate(history):
        if h.get("role") != "user":
            continue
        text = h.get("content") or ""
        goal_text = _extract_goal_text(text)
        if goal_text:
            return GoalSlot(
                text=goal_text,
                head_noun=_head_noun(goal_text),
                set_at_turn=i + 1,
                last_referenced_turn=i + 1,
            )
    return None


def derive_covered_from_history(
    history: Optional[List[Dict[str, str]]],
) -> CoveredTopics:
    """Stateless fallback: rebuild a covered-topics view by scanning
    every assistant turn in ``history``."""
    state = CoveredTopics()
    if not history:
        return state
    seen: List[str] = []
    for h in history:
        if h.get("role") != "assistant":
            continue
        text = h.get("content") or ""
        for w in _NOUN_RE.findall(text):
            wl = w.lower()
            if wl in _NOUN_STOPWORDS or len(wl) < 4:
                continue
            if wl not in seen:
                seen.append(wl)
        if len(seen) > 200:
            seen = seen[-200:]
    state.facts_seen = seen
    state.last_update = time.time()
    return state


def weave_goal(
    answer: str,
    *,
    goal: Optional[GoalSlot],
    current_query: str,
    mode: str,
    seed: str,
) -> str:
    """Optionally re-thread the original goal into a later answer.

    Fires when:
      * a goal is set and the head-noun isn't in the current query
        (i.e. the user has drifted),
      * we're in hybrid or creative mode,
      * the answer doesn't already mention the goal head-noun,
      * we win a probability roll keyed by ``seed`` (so identical
        replays are stable, but variance is non-trivial)."""
    if not answer or goal is None or not goal.text:
        return answer
    if mode == "deterministic":
        return answer
    cur = (current_query or "").lower()
    ans_lc = answer.lower()
    if goal.head_noun and goal.head_noun in cur:
        return answer
    if goal.head_noun and goal.head_noun in ans_lc:
        return answer
    p = 0.65 if mode == "creative" else 0.35
    import hashlib
    seed_hash = int(hashlib.sha256((seed + "|goal").encode("utf-8")).hexdigest(), 16)
    if (seed_hash % 100) >= int(p * 100):
        return answer
    if len(answer) > 2400:
        return answer
    framing = (
        "for the {topic} you mentioned"
        if goal.head_noun
        else "given what you're working on"
    ).format(topic=goal.head_noun)
    return f"{answer.rstrip()}\n\n(Threading this back to the original — {framing}, the same applies.)"


# ─── Theory-of-mind: covered topics + asymmetry flag ───────────────────────


@dataclass
class CoveredTopics:
    """Tracks which substantive topics the assistant has actually said
    something about in this session. Lets later turns avoid pretending
    a topic was covered when it wasn't, and lets us flag when the user
    references something we haven't addressed."""

    facts_seen: List[str] = field(default_factory=list)  # bounded
    last_update: float = 0.0


_COVERED_STATE: Dict[str, CoveredTopics] = {}
_COVERED_MAX_KEYS = 4096


def covered_update(
    session_id: Optional[str], assistant_text: str,
) -> Optional[CoveredTopics]:
    """Push the substantive nouns from an assistant turn into the
    covered-topics set."""
    if not session_id or not assistant_text:
        return None
    if len(_COVERED_STATE) > _COVERED_MAX_KEYS:
        cutoff = sorted(s.last_update for s in _COVERED_STATE.values())[len(_COVERED_STATE) // 2]
        for k in [k for k, v in _COVERED_STATE.items() if v.last_update <= cutoff]:
            _COVERED_STATE.pop(k, None)

    state = _COVERED_STATE.setdefault(session_id, CoveredTopics())
    nouns = [
        w.lower() for w in _NOUN_RE.findall(assistant_text or "")
        if w.lower() not in _NOUN_STOPWORDS and len(w) >= 4
    ]
    for n in nouns[:30]:
        if n not in state.facts_seen:
            state.facts_seen.append(n)
    state.facts_seen = state.facts_seen[-200:]
    state.last_update = time.time()
    return state


def get_covered(session_id: Optional[str]) -> CoveredTopics:
    if not session_id:
        return CoveredTopics()
    return _COVERED_STATE.get(session_id, CoveredTopics())


# Phrases that presuppose we already said something — "as I mentioned,"
# "like I said," "we covered," etc. Used by the asymmetry-flag pass.
_FALSE_PRESUPP_RE = re.compile(
    r"\b(?:as\s+i\s+(?:mentioned|said|noted|explained)|"
    r"like\s+i\s+said|"
    r"we\s+(?:covered|discussed|talked\s+about)|"
    r"earlier\s+i\s+(?:mentioned|said|noted))\b",
    re.IGNORECASE,
)


def flag_false_presupposition(
    answer: str,
    *,
    covered: CoveredTopics,
    seed: str,
) -> str:
    """If the answer claims to be re-stating a prior point but the
    relevant nouns aren't actually in our covered-topics set, soften
    the presupposition. Cheap, deterministic, prevents the model from
    inventing a shared context that doesn't exist."""
    if not answer:
        return answer
    if not _FALSE_PRESUPP_RE.search(answer):
        return answer
    sample = answer.lower()[:400]
    sample_nouns = [
        w for w in _NOUN_RE.findall(sample)
        if w.lower() not in _NOUN_STOPWORDS and len(w) >= 4
    ]
    if not sample_nouns:
        return answer
    overlap = any(
        n.lower() in covered.facts_seen for n in sample_nouns
    ) if covered and covered.facts_seen else False
    if overlap:
        return answer
    # No real prior coverage — soften the false presupposition.
    return _FALSE_PRESUPP_RE.sub("(noting this fresh)", answer, count=1)


# ─── Repair vs. contradiction ──────────────────────────────────────────────


_REPAIR_RE = re.compile(
    r"(?:^\s*wait\b[,.\s]|^\s*actually\b[,.\s]|"
    r"^\s*sorry[,.\s]+i\s+meant|^\s*i\s+meant\b|"
    r"^\s*let\s+me\s+rephrase|^\s*to\s+clarify|"
    r"^\s*scratch\s+that|^\s*correction[:,]\s)",
    re.IGNORECASE,
)


def maybe_repair(
    *,
    user_text: str,
    last_assistant: str,
) -> Optional[str]:
    """Distinguish a *self-edit* by the user ("wait, I meant X") from
    a contradiction of our previous answer.

    Returns a short bridge phrase to prepend to the new answer when
    a self-edit is detected. The caller should then re-run the engine
    against the corrected user text — the bridge cues "got it, here's
    the updated take" without sounding like the assistant was wrong.
    """
    if not user_text:
        return None
    if not _REPAIR_RE.search(user_text):
        return None
    # Make sure this isn't actually a contradiction — the contradiction
    # detector wins because "actually no, that's wrong" is both.
    if _CONTRADICTION_RE.search(user_text):
        return None
    return "Got it — taking the corrected version. Here's the updated take:"


# ─── Hedge mirroring ───────────────────────────────────────────────────────


def _hedge_density(text: str) -> float:
    """Count hedge tokens per 100 words — a proxy for how tentative
    the writer wants to sound."""
    if not text:
        return 0.0
    words = max(1, len(text.split()))
    hits = len(_HEDGE_WORDS.findall(text))
    return (hits / words) * 100.0


def mirror_hedging(answer: str, register: Register) -> str:
    """Match the user's hedge density — confident user → strip our
    hedges; tentative user → leave / lightly add hedges.

    Conservative: only strips obvious sentence-leading hedges when
    the user is in ``confident`` register. Never inserts hedges
    (``calibrate_hedges`` already owns that direction)."""
    if not answer:
        return answer
    if register.hedging != "confident":
        return answer
    out = answer
    out = re.sub(
        r"^\s*(?:i\s+think|i\s+believe|i\s+(?:would|'?d)\s+say|"
        r"i'?m\s+pretty\s+sure|maybe|perhaps|possibly|probably)[,.\s]+",
        "",
        out,
        count=1,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\b(?:i\s+think|i\s+believe|maybe|perhaps|possibly)\b\s*",
        "",
        out,
        count=2,
        flags=re.IGNORECASE,
    )
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    return out


# ─── Anaphora resolver (H12) ───────────────────────────────────────────────


_BARE_PRONOUN_RE = re.compile(
    r"\b(?:it|that|this|they|them|those|these|he|she|him|her)\b",
    re.IGNORECASE,
)

# A user message that is *just* a pronoun-fronted continuation —
# "what about it?", "and that?", "tell me more about them" — is a
# strong signal that we should resolve to the most recent anchor.
_ANAPHORIC_FOLLOWUP_RE = re.compile(
    r"^\s*(?:what\s+about|how\s+about|and|tell\s+me\s+(?:more\s+)?about|"
    r"more\s+on|why|when|where|how)\s+(?:it|that|this|them|those|these|he|she)\b"
    r"|^\s*(?:it|that|this|them|those|these|he|she)\s+(?:is|are|was|were|does|do|did)\b",
    re.IGNORECASE,
)


def is_anaphoric_followup(user_text: str) -> bool:
    """True if the user's message is a short pronoun-fronted continuation
    that almost certainly refers to a previous topic. Used to decide
    whether the response should explicitly bind the pronoun."""
    if not user_text:
        return False
    head = user_text.strip()
    if len(head) > 80:
        return False
    return bool(_ANAPHORIC_FOLLOWUP_RE.match(head))


def resolve_anaphora(
    user_text: str,
    digest: Dict[str, Any],
) -> Optional[str]:
    """Pick the most likely antecedent noun for a pronoun-fronted
    user turn. Returns the noun (lowercased) or None if we shouldn't
    bind.

    Heuristics:
      * The turn must contain a bare pronoun (``it``, ``that``, ``they``…).
      * The recency-weighted ``ranked`` list from the digest gives us a
        prior — pick the highest-scoring noun that isn't already in
        the user turn.
    """
    if not user_text or not digest:
        return None
    if not _BARE_PRONOUN_RE.search(user_text):
        return None
    cur_lc = user_text.lower()
    ranked = digest.get("ranked") or []
    for noun, _ in ranked:
        if noun and noun not in cur_lc:
            return noun
    return None


def bind_pronoun(
    answer: str,
    *,
    user_text: str,
    digest: Dict[str, Any],
) -> str:
    """If the user wrote an anaphoric follow-up and the answer doesn't
    already echo the antecedent noun, prepend a one-line bind so the
    reader can see what the pronoun refers to.

    Conservative: only fires when ``is_anaphoric_followup`` is True
    AND the answer is short (<400 chars; long answers usually echo
    the noun naturally)."""
    if not answer:
        return answer
    if not is_anaphoric_followup(user_text):
        return answer
    noun = resolve_anaphora(user_text, digest)
    if not noun:
        return answer
    if noun in answer.lower()[:200]:
        return answer
    return f"(re: {noun}) {answer}"


# ─── Active theory-of-mind: surface missing premises (H13) ─────────────────


# Words that signal the user is asking us to evaluate / reason about an
# unspecified subject — "is it good?", "should I do that?", "what's
# better?" — without naming the subject directly. Combined with an
# empty digest this is a strong signal we should ask back.
_OPEN_EVAL_RE = re.compile(
    r"\b(?:is\s+(?:it|that|this)\s+(?:good|bad|safe|risky|worth|right|wrong|okay)"
    r"|should\s+i\s+(?:do|use|try|pick)\s+(?:it|that|this)"
    r"|what'?s\s+(?:better|best|wrong|right)\b)",
    re.IGNORECASE,
)


def detect_missing_premise(
    user_text: str,
    digest: Dict[str, Any],
    *,
    history: Optional[List[Dict[str, str]]] = None,
) -> Optional[str]:
    """Return a short clarifying question if the user is asking an
    evaluative question with no antecedent in PRIOR turns.

    The reactive cousin (``flag_false_presupposition``) softens
    *outgoing* false claims; this one catches *incoming* underspec
    BEFORE we generate a guess.

    If ``history`` is provided, recompute the digest from history
    minus the current turn so the user's own evaluative phrase
    ("is it *good*?") doesn't self-supply an anchor and silence the
    check. Otherwise fall back to the supplied digest's anchors."""
    if not user_text:
        return None
    if not _OPEN_EVAL_RE.search(user_text):
        return None
    if history is not None:
        prior = [
            h for h in history
            if (h.get("content") or "").strip() != user_text.strip()
        ]
        if len(prior) == len(history) and history:
            prior = history[:-1]
        anchors = (working_memory_digest(prior) or {}).get("anchors") or []
    else:
        anchors = (digest or {}).get("anchors") or []
    if anchors:
        return None
    return (
        "Quick clarification — there isn't a clear subject in our "
        "thread yet. What specifically should I evaluate?"
    )


# ─── Cadence mirror (H14) ──────────────────────────────────────────────────


def _avg_sentence_len(text: str) -> float:
    if not text:
        return 0.0
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    sents = [s for s in sents if s]
    if not sents:
        return 0.0
    return sum(len(s.split()) for s in sents) / len(sents)


def mirror_cadence(answer: str, user_text: str) -> str:
    """If the user writes in short clipped sentences (<= 8 words avg)
    and the answer's first paragraph is one long sentence, split it
    on the nearest comma / em-dash / semicolon to better match.

    Conservative — only touches the first sentence; the rest of the
    answer keeps its original cadence."""
    if not answer or not user_text:
        return answer
    user_avg = _avg_sentence_len(user_text)
    if user_avg == 0 or user_avg > 9:
        return answer
    first_para = answer.split("\n\n", 1)[0]
    first_sent = re.split(r"(?<=[.!?])\s+", first_para.strip(), maxsplit=1)[0]
    if len(first_sent.split()) <= 16:
        return answer
    # Split on the first comma / em-dash / semicolon to break the
    # long lead sentence into two shorter ones. The split point can
    # be ``,`` ``;`` ``--`` ``—`` surrounded by optional whitespace —
    # all the natural break points a human would take a breath at.
    m = re.search(r"\s*(?:—|--|;|,)\s+(?=[A-Za-z])", first_sent)
    if not m:
        return answer
    cut = m.start()
    head, tail = first_sent[:cut].rstrip(), first_sent[m.end():].lstrip()
    if not head or not tail:
        return answer
    if not head.endswith((".", "!", "?")):
        head = head + "."
    tail = tail[0].upper() + tail[1:] if tail and tail[0].isalpha() else tail
    new_first = f"{head} {tail}"
    rest = answer[len(first_sent):]
    return new_first + rest


# ─── Curiosity hook (H15) — creative-mode-only ─────────────────────────────


_CURIOSITY_HOOKS = (
    "One thing I'd want to know to give you a sharper answer: ",
    "If you can share one detail it'd help: ",
    "One quick aside that would tighten this: ",
)


def add_curiosity_hook(
    answer: str,
    *,
    mode: str,
    user_text: str,
    seed: str,
    digest: Optional[Dict[str, Any]] = None,
) -> str:
    """In creative mode only, occasionally append a single
    sharpening question at the very end of the answer.

    Skipped when:
      * mode is not creative,
      * the answer already ends in a question,
      * the user's turn was very short (< 4 words — they want a
        quick reply, not more questions back),
      * answer is very long (> 1800 chars — the user already got a
        lot, don't pile on)."""
    if not answer or mode != "creative":
        return answer
    user_words = (user_text or "").split()
    if len(user_words) < 4:
        return answer
    if answer.rstrip().endswith("?"):
        return answer
    if len(answer) > 1800:
        return answer
    import hashlib
    seed_hash = int(hashlib.sha256((seed + "|cur").encode("utf-8")).hexdigest(), 16)
    # ~30% rate
    if (seed_hash % 100) >= 30:
        return answer
    hook = _CURIOSITY_HOOKS[seed_hash % len(_CURIOSITY_HOOKS)]
    # Pick a topic to ask about: the top digest anchor that isn't in
    # the answer, else a generic ask.
    follow = ""
    if digest:
        anchors = digest.get("anchors") or []
        ans_lc = answer.lower()
        for a in anchors:
            if a not in ans_lc:
                follow = f"what's the constraint around {a}?"
                break
    if not follow:
        follow = "what's the most important constraint here?"
    return f"{answer.rstrip()}\n\n{hook}{follow}"


# ─── Belief-update layer (H16) ─────────────────────────────────────────────


# Per-session ledger of confident factual claims the assistant has made.
# Each entry is a (subject, value) pair extracted from "X is Y" / "X are Y"
# patterns in confident assistant turns. We keep this small and short-lived;
# it only needs to remember the current session, not the user's lifetime.
@dataclass
class BeliefLedger:
    """Lightweight per-session record of confident factual assertions
    the assistant has made. Used by ``maybe_belief_update`` to detect
    when a new answer would silently flip an earlier one."""
    claims: Dict[str, str] = field(default_factory=dict)
    last_update: float = 0.0


_BELIEF_STATE: Dict[str, BeliefLedger] = {}
_BELIEF_TTL = 1800.0


# "X is Y" / "X are Y" / "X = Y" — keep both subject and value short.
_BELIEF_CLAIM_RE = re.compile(
    r"\b([A-Z][A-Za-z][A-Za-z\s\-']{1,40}?)\s+(?:is|are|equals|=)\s+"
    r"([A-Za-z0-9][A-Za-z0-9\-\s'\.]{1,40}?)(?=[\.,;\n!?]|$)",
)


def _norm_subject(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _norm_value(v: str) -> str:
    return re.sub(r"\s+", " ", (v or "").strip().lower())


def _extract_claims(text: str) -> List[tuple[str, str]]:
    """Pull (subject, value) tuples out of a confident assertion. Very
    conservative — only surface-level "X is Y" patterns where both
    halves are short and look noun-shaped."""
    if not text:
        return []
    found: List[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _BELIEF_CLAIM_RE.finditer(text):
        subj = _norm_subject(m.group(1))
        val = _norm_value(m.group(2))
        if not subj or not val or subj == val:
            continue
        if len(subj) < 3 or len(val) < 2:
            continue
        if subj.split()[0] in {"i", "we", "you", "they", "it", "that", "this"}:
            continue
        key = (subj, val)
        if key in seen:
            continue
        seen.add(key)
        found.append(key)
    return found


def belief_record(session_id: Optional[str], assistant_answer: str) -> None:
    """Record any confident "X is Y" claims from a fresh assistant
    answer into the per-session ledger. Capped at 32 claims per
    session to keep memory bounded."""
    if not session_id or not assistant_answer:
        return
    if len(_BELIEF_STATE) > 1024:
        cutoff = time.time() - _BELIEF_TTL
        for sid in list(_BELIEF_STATE.keys()):
            if _BELIEF_STATE[sid].last_update < cutoff:
                _BELIEF_STATE.pop(sid, None)
    ledger = _BELIEF_STATE.setdefault(session_id, BeliefLedger())
    for subj, val in _extract_claims(assistant_answer):
        ledger.claims[subj] = val
        if len(ledger.claims) > 32:
            ledger.claims.pop(next(iter(ledger.claims)))
    ledger.last_update = time.time()


def derive_beliefs_from_history(
    history: Optional[List[Dict[str, str]]],
) -> BeliefLedger:
    """Stateless fallback: scan all assistant turns in ``history`` and
    rebuild a belief ledger. Used when the in-process cache isn't
    populated for this session (multi-replica safety)."""
    state = BeliefLedger()
    if not history:
        return state
    for h in history:
        if h.get("role") != "assistant":
            continue
        for subj, val in _extract_claims(h.get("content") or ""):
            state.claims[subj] = val
    state.last_update = time.time()
    return state


_BELIEF_LOOKUP_VALUE_RE = re.compile(
    r"\b(?:is|are|equals|=|was|were)\s+([A-Za-z0-9][A-Za-z0-9\-\s'\.]{1,50}?)"
    r"(?=[\.,;\n!?]|$)",
    re.IGNORECASE,
)


def maybe_belief_update(
    answer: str,
    *,
    session_id: Optional[str],
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """If the current answer asserts "X is Z" but the session ledger
    already has "X is Y" with Y != Z, prepend an explicit belief
    update so the user can see the flip instead of being silently
    contradicted.

    Implementation note: rather than extracting claims from the new
    answer with the strict capitalised-subject regex (which misses
    "australia Day" / "australia day" — common after our register
    transforms), we iterate over EXISTING ledger subjects and look
    for "<subject> is/are <value>" anywhere in the new answer. This
    matches case-insensitively and survives later post-processing.
    """
    if not answer:
        return answer
    ledger = (
        _BELIEF_STATE.get(session_id) if session_id and session_id in _BELIEF_STATE
        else derive_beliefs_from_history(history)
    )
    if not ledger or not ledger.claims:
        return answer
    answer_lc = answer.lower()
    for subj, prior in ledger.claims.items():
        if not subj or not prior:
            continue
        idx = answer_lc.find(subj)
        if idx < 0:
            continue
        # Search the substring just after the subject for an
        # "is/are/= <value>" pattern.
        tail = answer[idx + len(subj): idx + len(subj) + 200]
        m = _BELIEF_LOOKUP_VALUE_RE.search(tail)
        if not m:
            continue
        val = _norm_value(m.group(1))
        if not val or val == prior:
            continue
        if prior in val or val in prior:
            continue
        return (
            f"Updating what I said earlier — I had \"{subj} is {prior}\" "
            f"but the better answer is \"{val}\". Here's the corrected take:\n\n"
            f"{answer}"
        )
    return answer


# ─── Listening-cost meter (H17) ────────────────────────────────────────────


# Phrases that signal the user is frustrated with the response *itself*
# (not the topic). When 3+ recent user turns hit any of these, switch
# the next reply into low-listening-cost mode: short, no jargon, no
# rhetorical scaffolding, no follow-up questions.
_FRUSTRATION_RE = re.compile(
    r"\b(?:no|nope|wrong|incorrect|that'?s\s+(?:not|wrong|off|incorrect)"
    r"|you'?re\s+(?:wrong|missing|not\s+listening|not\s+getting)"
    r"|i\s+(?:already|just)\s+(?:said|told\s+you)|listen|"
    r"stop|simpler|plain\s+english|too\s+(?:long|complex|complicated|wordy)"
    r"|tl;dr|just\s+(?:tell|answer|say)|get\s+to\s+the\s+point)\b",
    re.IGNORECASE,
)

# Jargon we strip in low-cost mode. Keep this short and high-precedence —
# we'd rather under-strip than mangle a technical answer the user actually
# wanted.
_JARGON_SUBS = (
    (re.compile(r"\butilize\b", re.IGNORECASE), "use"),
    (re.compile(r"\butilization\b", re.IGNORECASE), "use"),
    (re.compile(r"\bleverage\b", re.IGNORECASE), "use"),
    (re.compile(r"\bsubsequent(?:ly)?\b", re.IGNORECASE), "next"),
    (re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bfacilitate\b", re.IGNORECASE), "help"),
    (re.compile(r"\bendeavou?r\b", re.IGNORECASE), "try"),
    (re.compile(r"\bcommence\b", re.IGNORECASE), "start"),
    (re.compile(r"\bterminate\b", re.IGNORECASE), "stop"),
    (re.compile(r"\bdemonstrate\b", re.IGNORECASE), "show"),
    (re.compile(r"\bregarding\b", re.IGNORECASE), "about"),
)


def listening_cost(history: Optional[List[Dict[str, str]]]) -> int:
    """Count frustration cues across the last 4 user turns. Returns
    an integer 0..4. The worker treats >=2 as "lower the cost"."""
    if not history:
        return 0
    user_turns = [h for h in history if h.get("role") == "user"]
    recent = user_turns[-4:]
    score = 0
    for h in recent:
        text = h.get("content") or ""
        if _FRUSTRATION_RE.search(text):
            score += 1
    return score


def lower_cost(answer: str) -> str:
    """Apply low-listening-cost transformations: strip the longest
    paragraph if there are 3+, swap jargon for plain words, drop
    trailing follow-up questions, and cap to ~600 chars."""
    if not answer:
        return answer
    out = answer

    # Drop a trailing question (curiosity hook etc.) — the user is
    # frustrated, they don't want to be asked anything.
    paras = out.split("\n\n")
    if paras and paras[-1].rstrip().endswith("?") and len(paras) > 1:
        paras = paras[:-1]
    out = "\n\n".join(paras)

    for pat, repl in _JARGON_SUBS:
        out = pat.sub(repl, out)

    # Cap length: keep the first paragraph + first 2 sentences of the
    # second paragraph if there is one.
    paras = out.split("\n\n")
    head = paras[0].strip()
    tail_sents: List[str] = []
    if len(paras) > 1:
        tail_sents = re.split(r"(?<=[.!?])\s+", paras[1].strip())[:2]
    body = head + ("\n\n" + " ".join(tail_sents) if tail_sents else "")

    if len(body) > 600:
        sents = re.split(r"(?<=[.!?])\s+", body)
        keep: List[str] = []
        running = 0
        for s in sents:
            if running + len(s) > 600 and keep:
                break
            keep.append(s)
            running += len(s) + 1
        body = " ".join(keep).strip()
    # Hard truncate: if the very first sentence is already > 600
    # chars (or earlier passes prepended a scaffold like
    # "Plain-English first: " that pushed us over), cut at 600 and
    # tack on an ellipsis at the nearest word boundary.
    if len(body) > 600:
        cut = body[:600]
        sp = cut.rfind(" ")
        if sp > 540:
            cut = cut[:sp]
        body = cut.rstrip(",;: ") + "…"
    return body


# ─── Emotion-aware cadence (H18) ───────────────────────────────────────────


_IMPERATIVE_OPENERS_RE = re.compile(
    r"^(?:do\s+|go\s+|start\s+|stop\s+|use\s+|try\s+|just\s+|simply\s+|first\s*,?\s+|next\s*,?\s+)",
    re.IGNORECASE | re.MULTILINE,
)

_MOMENTUM_OPENERS = (
    "Here's a small step you can take next: ",
    "One thing that helps from here: ",
    "A gentle next move: ",
)


def emotion_cadence(answer: str, *, arc_state: str, seed: str) -> str:
    """Shape the answer to the emotional arc:

      * ``venting``    — drop bare imperatives in the lead, never
                         start with "Just …" / "Simply …" / "Do …".
                         These read as dismissive when the user is
                         off-loading.
      * ``recovering`` — prepend a small forward-momentum opener
                         (~25%) to nudge action without hurry. Skipped
                         on very short answers or answers that are
                         already action-oriented.
      * ``steady``     — no-op.
    """
    if not answer or not arc_state or arc_state == "steady":
        return answer
    out = answer
    if arc_state == "venting":
        # Soften the lead if it starts with an imperative or "just"/"simply".
        first_para, sep, rest = out.partition("\n\n")
        new_first = _IMPERATIVE_OPENERS_RE.sub(
            lambda _m: "It can help to ", first_para, count=1,
        )
        # If the lead opener was a bare imperative we now have a
        # lower-case start — re-uppercase.
        if new_first and new_first[0].islower():
            new_first = new_first[0].upper() + new_first[1:]
        out = new_first + sep + rest
        return out
    if arc_state == "recovering":
        if len(out) < 80:
            return out
        if out.lower().startswith(("here's", "one thing", "a gentle", "let's")):
            return out
        import hashlib
        seed_hash = int(hashlib.sha256((seed + "|emo").encode("utf-8")).hexdigest(), 16)
        if (seed_hash % 100) >= 25:
            return out
        opener = _MOMENTUM_OPENERS[seed_hash % len(_MOMENTUM_OPENERS)]
        return opener + out[0].lower() + out[1:]
    return out


# ─── Schema / script awareness (H19) ───────────────────────────────────────


# Cues that the user is asking for a procedure: "how do I open X",
# "steps to set up Y", "walk me through Z", "what's the process for W".
_SCRIPT_CUE_RE = re.compile(
    r"\b(?:how\s+do\s+i|how\s+can\s+i|how\s+to|steps?\s+to|"
    r"walk\s+me\s+through|guide\s+me\s+through|"
    r"what'?s\s+the\s+(?:process|procedure|workflow)\s+for|"
    r"what\s+are\s+the\s+steps|what'?s\s+the\s+best\s+way\s+to)\b",
    re.IGNORECASE,
)

# Already-numbered or bulleted answers — don't re-format what's
# already structured.
_ALREADY_STRUCTURED_RE = re.compile(
    r"(?m)^\s*(?:\d+[.\)]|[-*•]\s)",
)


def is_procedural_ask(user_text: str) -> bool:
    """True if the user appears to be asking for a procedure/script
    rather than a fact, opinion, or open-ended discussion."""
    if not user_text:
        return False
    return bool(_SCRIPT_CUE_RE.search(user_text))


def _split_into_clauses(text: str) -> List[str]:
    """Split a paragraph into clause-sized units suitable for step
    rendering. Splits on sentence boundaries and on " then "/", then "
    chains so a single long sentence becomes multiple steps."""
    if not text:
        return []
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    out: List[str] = []
    for s in sents:
        sub = re.split(r"\s*(?:,?\s+then\s+|;\s+|->\s+|→\s+)\s*", s)
        for part in sub:
            p = part.strip().rstrip(".")
            if not p:
                continue
            if len(p.split()) < 3:
                # Stitch tiny fragments to the previous step instead
                # of producing a one-word step.
                if out:
                    out[-1] = out[-1] + " " + p
                else:
                    out.append(p)
            else:
                out.append(p)
    return out


def structure_as_script(answer: str, *, user_text: str) -> str:
    """If the user asked a procedural question and the answer is a
    plain prose paragraph, re-render it as a numbered Step list with
    clear labels. Conservative — does nothing when:
      * the user wasn't asking for a procedure,
      * the answer is already bullets / numbered list,
      * the answer is too short to warrant step-shaping (< 60 chars),
      * we can only extract 0-1 distinct clauses.

    The first paragraph is treated as an intro and kept verbatim;
    only the body is restructured."""
    if not answer or not is_procedural_ask(user_text):
        return answer
    if _ALREADY_STRUCTURED_RE.search(answer):
        return answer
    if len(answer.strip()) < 60:
        return answer

    paras = answer.split("\n\n")
    intro = paras[0].strip()
    body = "\n\n".join(paras[1:]).strip() if len(paras) > 1 else ""

    # If there's no body, restructure the intro itself but only when
    # it has at least 2 sentences worth of stepwise content.
    target = body if body else intro
    steps = _split_into_clauses(target)
    if len(steps) < 2:
        return answer
    if len(steps) > 8:
        steps = steps[:8]

    rendered = "\n".join(
        f"{i + 1}. {s[0].upper() + s[1:] if s and s[0].isalpha() else s}."
        for i, s in enumerate(steps)
    )
    head = "Here's the procedure:" if not body else intro
    return f"{head}\n\n{rendered}"


# ─── Counterfactual mode (H20) ─────────────────────────────────────────────


# Cues that the user is asking us to entertain a hypothetical, not
# update real-world beliefs: "what if X were different", "suppose Y",
# "imagine if Z", "in a world where W".
_COUNTERFACTUAL_CUE_RE = re.compile(
    r"\b(?:what\s+if|what\s+would\s+happen\s+if|suppose(?:\s+that)?|"
    r"imagine\s+(?:if|that)|in\s+a\s+world\s+where|hypothetic(?:al(?:ly)?)?|"
    r"if\s+(?:we|you|they|i)\s+(?:assume|imagine|pretend))\b",
    re.IGNORECASE,
)


def is_counterfactual(user_text: str) -> bool:
    """True if the user is asking a hypothetical / counterfactual
    question that should NOT update the session's factual belief
    ledger."""
    if not user_text:
        return False
    return bool(_COUNTERFACTUAL_CUE_RE.search(user_text))


def frame_counterfactual(answer: str, *, user_text: str) -> str:
    """When the user is asking a hypothetical, prepend a clear
    register marker so the reader knows we are reasoning inside the
    hypothetical, not updating real-world facts.

    Conservative — only fires when the answer doesn't already open
    with one of the standard hypothetical openers."""
    if not answer or not is_counterfactual(user_text):
        return answer
    head = answer.lstrip()[:80].lower()
    if any(
        head.startswith(x) for x in (
            "in that hypothetical", "hypothetically", "in your scenario",
            "if that were", "in your what-if",
        )
    ):
        return answer
    return f"In that hypothetical: {answer[0].lower() + answer[1:]}"


# ─── Confidence calibration drift (H21) ────────────────────────────────────


@dataclass
class CalibrationState:
    """Per-session counter of how often we asserted confidently and
    how often the user pushed back (correction cue) on the very
    next turn. Used to lower the default certainty register when
    pushback rate gets high."""
    assertions: int = 0
    pushbacks: int = 0
    last_update: float = 0.0


_CALIBRATION_STATE: Dict[str, CalibrationState] = {}
_CALIBRATION_TTL = 1800.0


# Same family as the listening-cost meter, but scoped to single-turn
# pushback (correction directly after our last assertion). Used by
# the calibration tracker, not the cost meter.
_PUSHBACK_RE = re.compile(
    r"\b(?:no|nope|wrong|incorrect|that'?s\s+(?:not|wrong|off|incorrect)"
    r"|you'?re\s+(?:wrong|missing|not\s+(?:listening|getting|right))"
    r"|actually,?\s+(?:no|that'?s\s+wrong|it'?s\s+not)"
    r"|i\s+already\s+(?:said|told\s+you))\b",
    re.IGNORECASE,
)


def calibration_observe(
    session_id: Optional[str],
    *,
    user_text: str,
    last_assistant_was_confident: bool,
) -> None:
    """Update the calibration ledger for a session. Counts the
    previous assistant turn as an assertion if it was confident,
    and counts this user turn as a pushback if it matched the
    pushback regex."""
    if not session_id:
        return
    if len(_CALIBRATION_STATE) > 1024:
        cutoff = time.time() - _CALIBRATION_TTL
        for sid in list(_CALIBRATION_STATE.keys()):
            if _CALIBRATION_STATE[sid].last_update < cutoff:
                _CALIBRATION_STATE.pop(sid, None)
    state = _CALIBRATION_STATE.setdefault(session_id, CalibrationState())
    if last_assistant_was_confident:
        state.assertions += 1
        if user_text and _PUSHBACK_RE.search(user_text):
            state.pushbacks += 1
    state.last_update = time.time()


def derive_calibration_from_history(
    history: Optional[List[Dict[str, str]]],
) -> CalibrationState:
    """Stateless fallback: scan history pairs (assistant, user) and
    rebuild the calibration ledger. Used when the in-process cache
    isn't shared across replicas."""
    state = CalibrationState()
    if not history or len(history) < 2:
        return state
    for i in range(1, len(history)):
        prev = history[i - 1]
        cur = history[i]
        if prev.get("role") != "assistant" or cur.get("role") != "user":
            continue
        prev_text = (prev.get("content") or "").lower()
        is_confident = any(
            tok in prev_text for tok in (
                " is ", " are ", "definitely", "absolutely", "certainly",
                "the answer is", "of course",
            )
        )
        if is_confident:
            state.assertions += 1
            if _PUSHBACK_RE.search(cur.get("content") or ""):
                state.pushbacks += 1
    state.last_update = time.time()
    return state


def calibration_pushback_rate(
    session_id: Optional[str],
    history: Optional[List[Dict[str, str]]] = None,
) -> float:
    """Return pushback / assertions over the session, [0.0, 1.0].
    Returns 0 when we don't have at least 2 assertions to draw a
    rate from yet (avoids overreacting to a single early reject)."""
    state = (
        _CALIBRATION_STATE.get(session_id)
        if session_id and session_id in _CALIBRATION_STATE
        else derive_calibration_from_history(history)
    )
    if not state or state.assertions < 2:
        return 0.0
    return state.pushbacks / state.assertions


_CONFIDENT_OPENERS_RE = re.compile(
    r"^(?:Definitely[,\.\s]|Absolutely[,\.\s]|Certainly[,\.\s]|"
    r"Of\s+course[,\.\s]|Clearly[,\.\s])",
    re.IGNORECASE,
)


def temper_certainty(answer: str, *, pushback_rate: float) -> str:
    """If the session's pushback rate is high (>= 0.4), lower the
    default certainty register on the next reply: strip strong
    confidence openers, and prepend a soft hedge if the answer is
    a flat factual assertion that doesn't already hedge.

    Conservative: only fires above the rate threshold and only on
    answers under ~400 chars (long technical answers usually have
    their own structure and hedging built in)."""
    if not answer or pushback_rate < 0.4:
        return answer
    out = _CONFIDENT_OPENERS_RE.sub("", answer, count=1)
    if out is not answer:
        out = out.lstrip()
        if out and out[0].islower():
            out = out[0].upper() + out[1:]
    if len(out) > 400:
        return out
    head = out.lstrip()[:120].lower()
    already_hedged = any(
        h in head for h in (
            "i think", "likely", "based on", "best i can tell", "as far as",
            "to my knowledge", "i'd say", "leaning toward", "my read is",
        )
    )
    if already_hedged:
        return out
    return "Best I can tell — " + out[0].lower() + out[1:]


# NOTE: prior duplicate H19/H20/H21 implementations removed; the
# canonical versions live above (`is_procedural_ask`,
# `structure_as_script(answer, *, user_text)`, `is_counterfactual`,
# `frame_counterfactual`, `calibration_observe`,
# `calibration_pushback_rate`, `temper_certainty`).


# ─── Memory consolidation (H22) ────────────────────────────────────────────


# Anchors / goals / belief subjects that came up early but never got
# referenced again should not stay equally salient forever — that's
# how an assistant ends up looping back to "for the Iceland trip you
# mentioned…" 30 turns after the user moved on. The consolidation
# layer summarises a long session into a single durable line and
# uses that summary, not the raw history, on the next interaction.
@dataclass
class SessionConsolidation:
    """Per-session compressed memory: a 1-line "what we agreed on"
    plus the count of turns it summarises. Used to seed the next
    session's context without re-deriving from raw history every
    turn."""

    summary: str = ""
    turns_summarised: int = 0
    last_update: float = 0.0


_CONSOLIDATION_STATE: Dict[str, SessionConsolidation] = {}
_CONSOLIDATION_TTL = 86400.0  # 24h
_CONSOLIDATION_MIN_TURNS = 8  # only consolidate "long" sessions


def _consolidate_summary(history: List[Dict[str, str]]) -> str:
    """Build a 1-line summary of a long session.

    Heuristic — no LLM call needed. Pull:
      * the goal (if any) from the early user turns, **only if the
        user has referenced its head noun within the last
        _DECAY_AFTER_TURNS turns** — otherwise the goal is stale
        and re-surfacing it would defeat H23 salience decay.
      * the top recency-weighted anchor noun (after applying the
        same salience filter the digest uses downstream),
      * the most-recent confident belief subject + value (if any).
    """
    if not history:
        return ""

    parts: List[str] = []

    goal = derive_goal_from_history(history)
    goal_is_fresh = False
    if goal and goal.text and goal.head_noun:
        # Look at the most-recent _DECAY_AFTER_TURNS user turns and
        # see whether the goal's head noun appeared in any of them
        # AFTER the turn it was first stated (the statement turn
        # itself trivially mentions the head noun and would always
        # mark the goal fresh).
        user_indices = [
            i for i, h in enumerate(history) if h.get("role") == "user"
        ]
        # Find the index of the user turn that originally stated the
        # goal: the first user turn that triggers an _extract_goal_text
        # match. Anything strictly after that turn that re-mentions
        # the head noun counts as a refresh.
        goal_set_idx: Optional[int] = None
        for i in user_indices:
            if _extract_goal_text(history[i].get("content") or ""):
                goal_set_idx = i
                break
        if goal_set_idx is not None:
            after_goal = [
                (history[i].get("content") or "").lower()
                for i in user_indices if i > goal_set_idx
            ]
            window = after_goal[-_DECAY_AFTER_TURNS:]
            if window:
                goal_is_fresh = goal.head_noun in " ".join(window)
        if goal_is_fresh:
            parts.append(f"working on {goal.text}")

    digest = working_memory_digest(history)
    digest = decay_anchors(digest)
    if digest.get("anchors"):
        anchor = digest["anchors"][0]
        if not (goal_is_fresh and anchor == goal.head_noun):
            parts.append(f"current focus is {anchor}")

    beliefs = derive_beliefs_from_history(history)
    if beliefs and beliefs.claims:
        subj, val = next(reversed(list(beliefs.claims.items())))
        parts.append(f"established that {subj} is {val}")

    if not parts:
        return ""
    out = "; ".join(parts)
    if len(out) > 180:
        out = out[:177] + "…"
    return out


def consolidate_session(
    session_id: Optional[str],
    history: Optional[List[Dict[str, str]]],
) -> Optional[SessionConsolidation]:
    """Build (and cache) a 1-line summary of a long session. Returns
    None if the session isn't long enough to consolidate yet."""
    if not session_id or not history:
        return None
    if len(history) < _CONSOLIDATION_MIN_TURNS:
        return None
    if len(_CONSOLIDATION_STATE) > 1024:
        cutoff = time.time() - _CONSOLIDATION_TTL
        for sid in list(_CONSOLIDATION_STATE.keys()):
            if _CONSOLIDATION_STATE[sid].last_update < cutoff:
                _CONSOLIDATION_STATE.pop(sid, None)
    summary = _consolidate_summary(history)
    if not summary:
        return None
    cs = SessionConsolidation(
        summary=summary,
        turns_summarised=len(history),
        last_update=time.time(),
    )
    _CONSOLIDATION_STATE[session_id] = cs
    return cs


def get_consolidation(
    session_id: Optional[str],
) -> Optional[SessionConsolidation]:
    """Return the cached consolidation for ``session_id`` if any."""
    if not session_id:
        return None
    return _CONSOLIDATION_STATE.get(session_id)


def derive_consolidation_from_history(
    history: Optional[List[Dict[str, str]]],
) -> Optional[SessionConsolidation]:
    """Stateless fallback: build a consolidation directly from a
    long history. Used when the in-process cache is cold (multi-
    replica safety) and the session is long enough to merit one."""
    if not history or len(history) < _CONSOLIDATION_MIN_TURNS:
        return None
    summary = _consolidate_summary(history)
    if not summary:
        return None
    return SessionConsolidation(
        summary=summary,
        turns_summarised=len(history),
        last_update=time.time(),
    )


def weave_consolidation(
    answer: str,
    *,
    session_id: Optional[str],
    history: Optional[List[Dict[str, str]]],
    current_query: str,
    mode: str,
    seed: str,
) -> str:
    """When a session is long AND the user's current turn is short
    or topic-shifting AND the answer doesn't already echo the
    consolidated context, prepend a one-line "Picking up from where
    we left off — …" callback.

    Conservative — fires once per session-shift, only in hybrid /
    creative, and skipped when the consolidation is empty or the
    answer already references its anchors."""
    if not answer or mode == "deterministic":
        return answer
    cs = (
        get_consolidation(session_id)
        if session_id and session_id in _CONSOLIDATION_STATE
        else derive_consolidation_from_history(history)
    )
    if cs is None or not cs.summary:
        return answer
    cur_lc = (current_query or "").lower()
    ans_lc = answer.lower()
    summary_lc = cs.summary.lower()
    summary_tokens = [
        t for t in re.split(r"[\s,;:]+", summary_lc)
        if len(t) >= 4 and t not in _NOUN_STOPWORDS
    ]
    if any(t in ans_lc for t in summary_tokens[:4]):
        return answer
    # Only weave when the user's turn is short / topic-shifting (≤ 60
    # chars) — otherwise the user is clearly still inside the same
    # frame and the callback would be redundant.
    if len(current_query or "") > 60:
        return answer
    short_summary = cs.summary if len(cs.summary) <= 120 else cs.summary[:117] + "…"
    return f"Picking up from where we left off — {short_summary}.\n\n{answer}"


# ─── Salience decay (H23) ──────────────────────────────────────────────────


# Anchors and goals fade when the user stops referencing them. The
# digest is already recency-weighted (0.5 ** turns_ago), but goals
# carry forever in `_GOAL_STATE` until the session is reaped. The
# decay layer removes a goal from the in-process cache when its
# head noun hasn't been touched in 8+ turns AND drops anchors below
# a minimum salience threshold from the working-memory digest the
# downstream layers see.
_DECAY_AFTER_TURNS = 8
_MIN_ANCHOR_SCORE = 0.10  # below this, the anchor is "stale"


def decay_goal_if_stale(
    session_id: Optional[str],
    *,
    current_turn: int,
) -> bool:
    """If the in-process goal slot hasn't been referenced in
    ``_DECAY_AFTER_TURNS`` turns, drop it. Returns True if a goal
    was decayed.

    The user moving to a new topic for 8+ turns is a strong signal
    that the original frame is no longer the right thing to weave
    into every answer. Without this, ``weave_goal`` keeps prepending
    "for the trip you mentioned…" forever."""
    if not session_id:
        return False
    slot = _GOAL_STATE.get(session_id)
    if slot is None or not slot.text:
        return False
    if current_turn - slot.last_referenced_turn >= _DECAY_AFTER_TURNS:
        _GOAL_STATE.pop(session_id, None)
        return True
    return False


def decay_anchors(
    digest: Dict[str, Any],
    *,
    min_score: float = _MIN_ANCHOR_SCORE,
) -> Dict[str, Any]:
    """Return a copy of ``digest`` with stale anchors stripped.

    An anchor is "stale" when its recency-weighted score is below
    ``min_score`` — i.e. it hasn't been mentioned in the last 3
    turns (0.5 ** 3 = 0.125, just above floor) and never with high
    repetition. The original digest is left untouched."""
    if not digest:
        return digest
    ranked = digest.get("ranked") or []
    fresh = [(w, s) for w, s in ranked if s >= min_score]
    if not fresh:
        # Don't strip everything — keep at least the top item so the
        # callback weaver still has something to anchor against.
        fresh = ranked[:1]
    out = dict(digest)
    out["ranked"] = fresh
    out["anchors"] = [w for w, _ in fresh[:5]]
    return out


# ─── Audience modeling (H24) ───────────────────────────────────────────────


# Track the user's apparent expertise level by sniffing vocabulary
# density and follow-up specificity. Tune the next answer's reading
# level to match — terse jargon-heavy users get terse jargon-heavy
# answers; long-form layperson users get scaffolded explanations.
@dataclass
class AudienceProfile:
    """Per-session estimate of the user's expertise level on the
    current topic. ``expertise`` is a soft 0..1 score (0 = novice,
    1 = expert). ``samples`` counts how many user turns we've
    measured — below 2, we don't trust the score yet."""

    expertise: float = 0.5
    samples: int = 0
    last_update: float = 0.0


_AUDIENCE_STATE: Dict[str, AudienceProfile] = {}


# Domain-agnostic markers of expert vocabulary: technical Latin / Greek
# affixes, code-shaped tokens (snake_case / camelCase), explicit jargon
# acronyms, numeric units. The list is intentionally small and broad
# so it catches "tachycardia" / "kubernetes" / "kwargs" / "MTU" without
# over-fitting to any one domain.
_EXPERT_TOKEN_RE = re.compile(
    r"\b(?:[a-z]+_[a-z_]+"  # snake_case
    r"|[a-z]+[A-Z][a-zA-Z]+"  # camelCase
    r"|[A-Z]{2,5}\b"  # ACRONYM
    r"|\d+(?:\.\d+)?(?:ms|kb|mb|gb|hz|khz|mhz|ghz|px|rem|em|qps|rps|tps)\b"
    r"|\b\w*(?:itis|osis|emia|opathy|otomy|ectomy|kernel|protocol|"
    r"algorithm|coefficient|asymptote|integral|kubernetes|prometheus|"
    r"redis|postgres|nginx|kwargs|mutex|semaphore)\w*"  # jargon
    r")\b"
)

# Markers of "novice" register — explicit asks for explanation, basic
# vocab. Not penalising, just informative.
_NOVICE_RE = re.compile(
    r"\b(?:explain\s+like\s+i'?m|eli5|"
    r"what\s+(?:is|does|are)\s+(?:a\s+|an\s+|the\s+)?\w+(?:\?|$)"
    r"|i\s+don'?t\s+(?:understand|know|get)|"
    r"can\s+you\s+(?:simplify|break\s+it\s+down|explain))\b",
    re.IGNORECASE,
)


def _measure_expertise(text: str) -> Optional[float]:
    """Score one user turn 0..1 on apparent expertise. Returns
    None when the turn is too short to measure (< 20 chars) so we
    don't update the profile from "yes" / "ok" turns."""
    if not text or len(text) < 20:
        return None
    if _NOVICE_RE.search(text):
        return 0.15
    n_expert = len(_EXPERT_TOKEN_RE.findall(text))
    n_words = max(1, len(text.split()))
    density = n_expert / n_words
    # Map density 0..0.20 → 0.3..1.0 (a 5-word turn with 1 jargon
    # token already lands at the upper half).
    score = 0.3 + min(0.7, density * 3.5)
    return min(1.0, score)


def audience_observe(
    session_id: Optional[str],
    user_text: str,
    *,
    history: Optional[List[Dict[str, str]]] = None,
) -> AudienceProfile:
    """Update the audience profile from one user turn. Returns the
    current state regardless of whether this turn moved it.

    On the first observation in a fresh session, seed the profile
    by replaying any prior user turns in ``history`` so the very
    next response can already be tuned (otherwise samples=1 keeps
    the tuner gated until turn 3+ of the same session)."""
    if not session_id:
        return AudienceProfile()
    if len(_AUDIENCE_STATE) > 1024:
        cutoff = time.time() - 1800
        for sid in list(_AUDIENCE_STATE.keys()):
            if _AUDIENCE_STATE[sid].last_update < cutoff:
                _AUDIENCE_STATE.pop(sid, None)
    is_fresh = session_id not in _AUDIENCE_STATE
    state = _AUDIENCE_STATE.setdefault(session_id, AudienceProfile())
    if is_fresh and history:
        # Seed from prior user turns so the tuner has ≥ 2 samples
        # immediately when a long history is replayed.
        for h in history:
            if h.get("role") != "user":
                continue
            score = _measure_expertise(h.get("content") or "")
            if score is None:
                continue
            alpha = 0.4
            state.expertise = (1.0 - alpha) * state.expertise + alpha * score
            state.samples += 1
    score = _measure_expertise(user_text)
    if score is not None:
        alpha = 0.4
        state.expertise = (1.0 - alpha) * state.expertise + alpha * score
        state.samples += 1
    state.last_update = time.time()
    return state


def derive_audience_from_history(
    history: Optional[List[Dict[str, str]]],
) -> AudienceProfile:
    """Stateless fallback: replay the audience EMA from a history
    list. Used when the in-process cache is empty (multi-replica)."""
    state = AudienceProfile()
    if not history:
        return state
    for h in history:
        if h.get("role") != "user":
            continue
        score = _measure_expertise(h.get("content") or "")
        if score is None:
            continue
        alpha = 0.4
        state.expertise = (1.0 - alpha) * state.expertise + alpha * score
        state.samples += 1
    state.last_update = time.time()
    return state


def get_audience(
    session_id: Optional[str],
    *,
    history: Optional[List[Dict[str, str]]] = None,
) -> AudienceProfile:
    """Prefer cached audience profile; fall back to history scan."""
    if session_id and session_id in _AUDIENCE_STATE:
        return _AUDIENCE_STATE[session_id]
    return derive_audience_from_history(history)


# Phrases that mark "novice scaffolding" — kept short / common so the
# transform reads as if a person added them, not a template.
_NOVICE_SCAFFOLDS = (
    "Quick context first: ",
    "Short version up front: ",
    "Plain-English first: ",
    "Big picture before the details: ",
)


def tune_for_audience(
    answer: str,
    *,
    profile: AudienceProfile,
    seed: str,
) -> str:
    """Adjust reading level to match the audience profile.

    * Expert (>= 0.65, >= 2 samples): strip novice scaffolds ("Let's
      break this down", "First, what is X?") and trim a leading
      definitional sentence if the body already uses the term.
    * Novice (<= 0.30, >= 2 samples): prepend a short plain-English
      lead so the user has a hook before the technical body.
    * Mid (0.31..0.64) or low-confidence (samples < 2): no change.
    """
    if not answer or profile.samples < 2:
        return answer

    if profile.expertise >= 0.65:
        # Strip novice scaffolds in a loop so an answer that opens
        # with multiple ("Let's break this down. First, what is X?
        # At a high level …") is fully de-scaffolded for an expert.
        out = answer
        scaffold_re = re.compile(
            r"^(?:Let'?s\s+break\s+this\s+down[\.,:]?\s*"
            r"|First,?\s+what\s+(?:is|are)\s+(?:a\s+|an\s+|the\s+)?\w+\??\s*"
            r"|To\s+start,?\s+"
            r"|Let'?s\s+start\s+(?:with\s+the\s+basics)?[\.,:]?\s*"
            r"|At\s+a\s+high\s+level[\.,:]?\s*"
            r"|Quick\s+context\s+first:\s*"
            r"|Short\s+version\s+up\s+front:\s*"
            r"|Plain-English\s+first:\s*"
            r"|Big\s+picture\s+before\s+the\s+details:\s*)",
            re.IGNORECASE,
        )
        for _ in range(4):
            new = scaffold_re.sub("", out, count=1)
            if new == out:
                break
            out = new
        if out and out != answer and out[0].islower():
            out = out[0].upper() + out[1:]
        return out

    if profile.expertise <= 0.35:
        head_lc = answer.lstrip()[:120].lower()
        already_scaffolded = any(
            head_lc.startswith(s.lower()) for s in _NOVICE_SCAFFOLDS
        )
        if already_scaffolded:
            return answer
        # Pick a stable scaffold from the seed so identical inputs are
        # reproducible but different sessions vary.
        h = hashlib.sha256(seed.encode("utf-8")).digest()
        scaffold = _NOVICE_SCAFFOLDS[h[0] % len(_NOVICE_SCAFFOLDS)]
        return f"{scaffold}{answer[0].lower() + answer[1:]}"

    return answer


# ─── Final register-mirror pass ────────────────────────────────────────────


_EMOJI_TRIM_RE = re.compile(_EMOJI_RE.pattern, flags=re.UNICODE)


def mirror_register(answer: str, register: Register) -> str:
    """Soft post-process that nudges the response toward the user's
    register. Intentionally conservative — never changes meaning,
    only drops or trims surface features."""
    if not answer:
        return answer

    out = answer

    # If the user used no emoji, strip emoji from our answer (we have
    # very little, but the few that slip in feel off when the user
    # is being terse / formal).
    if not register.uses_emoji:
        out = _EMOJI_TRIM_RE.sub("", out)

    # Terse user → trim sign-off-y filler from the tail.
    if register.length_pref == "terse" and len(out) > 240:
        sentences = re.split(r"(?<=[.!?])\s+", out.strip())
        if len(sentences) > 3:
            out = " ".join(sentences[:3]).rstrip() + (
                ""
                if sentences[2].endswith((".", "!", "?"))
                else "."
            )

    # Formal user with no contractions → expand a couple of common
    # contractions. Cheap, never wrong, and helps the response not
    # feel chatty when the user wrote three paragraphs of formal
    # English.
    if register.formality == "formal":
        out = re.sub(r"\bI'm\b", "I am", out)
        out = re.sub(r"\bdon't\b", "do not", out)
        out = re.sub(r"\bcan't\b", "cannot", out)
        out = re.sub(r"\bit's\b", "it is", out)

    return out


# ─── Top-level convenience: run the full layer ──────────────────────────────


def humanize(
    answer: str,
    *,
    user_text: str,
    history: Optional[List[Dict[str, str]]] = None,
    mode: str = "hybrid",
    h_score: Optional[float] = None,
    session_id: Optional[str] = None,
    seed: Optional[str] = None,
    is_factual_fastpath: bool = False,
    repair_bridge: Optional[str] = None,
) -> str:
    """Run the full human-brain post-process on a candidate answer.

    Order:
      1. (Skipped here — register is detected by the worker pre-call
         and arc is updated pre-call too; both are cheap to redo if
         the caller didn't.)
      2. ``frame_for_mode`` if this is a factual fast-path answer.
      3. ``calibrate_hedges`` against ``h_score``.
      4. ``weave_callback`` against the working-memory digest.
      5. ``mirror_register`` to match the user's register.
    """
    if not answer:
        return answer

    s = seed or f"{user_text}|{session_id or ''}|{mode}"
    out = answer

    if is_factual_fastpath:
        try:
            out = frame_for_mode(out, mode=mode, seed=s)
        except Exception:
            pass

    try:
        out = calibrate_hedges(out, h_score=h_score, mode=mode)
    except Exception:
        pass

    # Mirror runs BEFORE callback so the terse-trim in mirror can't
    # eat a callback paragraph appended by the next step. Callbacks
    # are deliberately small (one parenthetical sentence) and never
    # need trimming.
    try:
        recent_user = [
            h.get("content", "") for h in (history or []) if h.get("role") == "user"
        ]
        reg = detect_register(user_text, recent_user_turns=recent_user)
        out = mirror_register(out, reg)
        # Hedge mirroring (H10): match the user's certainty register.
        out = mirror_hedging(out, reg)
    except Exception:
        pass

    try:
        digest = working_memory_digest(history)
        # Salience decay (H23): strip stale anchors before downstream
        # layers (callbacks, anaphora, curiosity hooks) read the
        # digest. Anchors mentioned 3+ turns ago without repetition
        # fall below threshold and stop polluting the working memory.
        digest = decay_anchors(digest)
        out = weave_callback(
            out, digest=digest, current_query=user_text, mode=mode, seed=s,
        )
    except Exception:
        digest = {}

    # Salience decay (H23) — goal half: drop the in-process goal slot
    # if the user hasn't referenced its head noun in 8+ turns. Stops
    # weave_goal from looping back to a stale frame forever.
    try:
        cur_turn = (history and len(history)) or 0
        decay_goal_if_stale(session_id, current_turn=cur_turn)
    except Exception:
        pass

    # Anaphora bind (H12): if the user wrote "what about it?" and the
    # answer doesn't echo the antecedent, prepend a one-line bind.
    try:
        out = bind_pronoun(out, user_text=user_text, digest=digest)
    except Exception:
        pass

    # Cadence mirror (H14): match short-clipped users with a shorter
    # opening sentence.
    try:
        out = mirror_cadence(out, user_text)
    except Exception:
        pass

    # Curiosity hook (H15): creative mode only, ~30%, append one
    # sharpening question.
    try:
        out = add_curiosity_hook(
            out, mode=mode, user_text=user_text, seed=s, digest=digest,
        )
    except Exception:
        pass

    # Theory-of-mind (H8): never claim "as I mentioned" if we didn't.
    # Prefer the in-process cache; fall back to history-derived state
    # so multi-replica workers (where _COVERED_STATE isn't shared)
    # still get correct behaviour.
    try:
        covered = (
            get_covered(session_id)
            if session_id and session_id in _COVERED_STATE
            else derive_covered_from_history(history)
        )
        out = flag_false_presupposition(out, covered=covered, seed=s)
    except Exception:
        pass

    # Goal carry-over (H7): re-thread the original frame when the user
    # has drifted away from it. Same cache → fallback pattern.
    try:
        goal = (
            get_goal(session_id)
            if session_id and session_id in _GOAL_STATE
            else derive_goal_from_history(history)
        )
        out = weave_goal(
            out, goal=goal, current_query=user_text, mode=mode, seed=s,
        )
    except Exception:
        pass

    # Counterfactual framing (H20): if the user is asking a
    # hypothetical, mark the register so we don't silently update
    # the belief ledger with hypothetical claims. Runs BEFORE belief
    # update so the prefixed answer doesn't get treated as a real
    # assertion.
    is_cf = False
    try:
        is_cf = is_counterfactual(user_text)
        out = frame_counterfactual(out, user_text=user_text)
    except Exception:
        pass

    # Belief update (H16): skip when we're in a counterfactual frame
    # — hypothetical "X is Y" statements should not be flagged as
    # contradictions of real-world claims.
    if not is_cf:
        try:
            out = maybe_belief_update(
                out, session_id=session_id, history=history,
            )
        except Exception:
            pass

    # Schema/script awareness (H19): if the user asked for a
    # procedure, render the answer as numbered steps instead of
    # prose. Runs after belief-update so the "Updating what I said
    # earlier" prefix isn't swallowed by step extraction.
    try:
        out = structure_as_script(out, user_text=user_text)
    except Exception:
        pass

    # Confidence calibration drift (H21): if the user has been
    # pushing back on confident claims, lower the certainty register.
    try:
        rate = calibration_pushback_rate(session_id, history)
        out = temper_certainty(out, pushback_rate=rate)
    except Exception:
        pass

    # Emotion-aware cadence (H18): venting → no bare imperatives;
    # recovering → small forward-momentum opener.
    try:
        arc = get_arc(session_id) if session_id else None
        if arc is not None:
            out = emotion_cadence(out, arc_state=arc.state, seed=s)
    except Exception:
        pass

    # Audience modeling (H24): observe the current user turn into the
    # per-session profile, then tune the answer's reading level.
    # Runs BEFORE lower_cost so a frustrated-user response still
    # gets capped after the scaffold is applied.
    try:
        if session_id:
            audience_observe(session_id, user_text, history=history)
        profile = get_audience(session_id, history=history)
        out = tune_for_audience(out, profile=profile, seed=s)
    except Exception:
        pass

    # Memory consolidation (H22): on long sessions where the user is
    # picking up after a topic shift, prepend a one-line "Picking up
    # from where we left off — …" so the response signals continuity
    # without re-deriving the whole context. No-op when the session
    # is too short to have anything meaningful to consolidate.
    # Runs BEFORE lower_cost for the same length-cap reason.
    try:
        if session_id:
            consolidate_session(session_id, history)
        out = weave_consolidation(
            out, session_id=session_id, history=history,
            current_query=user_text, mode=mode, seed=s,
        )
    except Exception:
        pass

    # Listening-cost meter (H17): if the last few user turns were
    # frustrated cues, lower the cost — strip jargon, drop trailing
    # questions, cap length. Runs LAST so it can collapse anything
    # the earlier passes added (callbacks, curiosity hooks, goal
    # weaves, audience scaffolds, consolidation prefixes) when the
    # user is clearly not listening.
    try:
        if listening_cost(history) >= 2:
            out = lower_cost(out)
    except Exception:
        pass

    # Repair bridge (H9): if the worker detected a self-edit by the
    # user, prepend the bridge phrase so the response acknowledges
    # the correction without sounding like *we* were wrong.
    if repair_bridge:
        out = f"{repair_bridge}\n\n{out}"

    # After we've shaped the final answer, register it as covered so
    # later turns can rely on the theory-of-mind state, AND record
    # any confident claims for the belief ledger. Counterfactual
    # answers do NOT update the belief ledger — hypothetical "X is Y"
    # statements should never be flagged as contradictions of real
    # claims later. The calibration ledger is derived statelessly
    # from history at read time, so we don't need to bookkeep it
    # here.
    try:
        if session_id:
            covered_update(session_id, out)
            if not is_cf:
                belief_record(session_id, out)
    except Exception:
        pass

    return out


__all__ = [
    "Register",
    "ArcState",
    "GoalSlot",
    "CoveredTopics",
    "detect_register",
    "arc_update",
    "get_arc",
    "frame_for_mode",
    "calibrate_hedges",
    "working_memory_digest",
    "weave_callback",
    "maybe_self_correct",
    "maybe_repair",
    "mirror_register",
    "mirror_hedging",
    "goal_update",
    "get_goal",
    "derive_goal_from_history",
    "weave_goal",
    "covered_update",
    "get_covered",
    "derive_covered_from_history",
    "flag_false_presupposition",
    "is_anaphoric_followup",
    "resolve_anaphora",
    "bind_pronoun",
    "detect_missing_premise",
    "mirror_cadence",
    "add_curiosity_hook",
    "BeliefLedger",
    "belief_record",
    "derive_beliefs_from_history",
    "maybe_belief_update",
    "listening_cost",
    "lower_cost",
    "emotion_cadence",
    "is_procedural_ask",
    "structure_as_script",
    "is_counterfactual",
    "frame_counterfactual",
    "CalibrationState",
    "calibration_observe",
    "derive_calibration_from_history",
    "calibration_pushback_rate",
    "temper_certainty",
    "SessionConsolidation",
    "consolidate_session",
    "get_consolidation",
    "derive_consolidation_from_history",
    "weave_consolidation",
    "decay_goal_if_stale",
    "decay_anchors",
    "AudienceProfile",
    "audience_observe",
    "derive_audience_from_history",
    "get_audience",
    "tune_for_audience",
    "humanize",
]
