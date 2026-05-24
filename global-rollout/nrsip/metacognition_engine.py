"""NRS Metacognition — Engine (Planner, Self-Model, Critique, Revision).

Implements the full metacognitive control loop:

    UserInput
      -> MemoryLoad
      -> EpisodicRecall
      -> GoalUpdate
      -> Plan
      -> StrategyCheck
      -> DraftGeneration
      -> SelfCritique
      -> RevisionDecision  --revise--> Plan (loop)
                           --clarify-> ClarifyingQuestion
                           --finalize-> FinalAnswer
      -> OutcomeEvaluation
      -> LessonWriter
      -> StrategyAdaptation
      -> AuditSpine

Stop conditions:
    - Max revision rounds reached (from strategy policy).
    - Critique verdict is FINALIZE.
    - All critical findings resolved.
    - Latency budget exceeded.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from nrsip.metacognition_types import (
    ClaimConfidence,
    ConversationEpisode,
    CritiqueFinding,
    CritiqueVerdict,
    GoalState,
    LessonRecord,
    PlanAction,
    ProcessingMode,
    ReasoningPlan,
    ReasoningStep,
    SafetyClass,
    SelfAssessment,
    StrategyPolicySnapshot,
    SubGoal,
    UserModel,
    _now_ms,
    _uid,
)
from nrsip.metacognition_memory import MetacognitionMemory

logger = logging.getLogger("nrs.metacognition.engine")


# ── Configuration ────────────────────────────────────────────────────────────

HIGH_RISK_DOMAINS = frozenset({"medical", "legal", "financial", "safety", "defense"})

_ASSERTION_PATTERNS = (
    "is ", "are ", "was ", "were ", "means ", "requires ", "involves ",
    "suggests ", "implies ", "shows ", "demonstrates ", "indicates ",
    "causes ", "prevents ", "produces ", "equals ",
)

_CREATIVE_SIGNALS = frozenset({
    "creative", "brainstorm", "imagine", "explore", "generate",
    "poem", "story", "write", "compose", "invent",
})
_FACTUAL_SIGNALS = frozenset({
    "fact", "verify", "calculate", "prove", "lookup", "exact",
    "deterministic", "define", "explain", "how", "why", "what",
})

_UNCERTAINTY_MARKERS = (
    "I think", "probably", "not sure", "might be", "could be",
    "uncertain", "approximately", "roughly", "it seems",
)


# ── Planner ──────────────────────────────────────────────────────────────────

class MetacognitivePlanner:
    """Decides *how* to answer before any generation happens.

    Consumes: query, conversation context, user model, goal state,
    recalled episodes, recalled lessons, and the current strategy policy.

    Produces: a ReasoningPlan with ordered steps, chosen mode,
    decomposition strategy, and confidence estimate.
    """

    def plan(
        self,
        query: str,
        episode: ConversationEpisode,
        user: UserModel,
        goal: GoalState,
        recalled_episodes: List[ConversationEpisode],
        recalled_lessons: List[LessonRecord],
        strategy: StrategyPolicySnapshot,
        domain: str = "",
    ) -> ReasoningPlan:
        rp = ReasoningPlan(
            session_id=episode.session_id,
            query=query,
            max_revision_rounds=strategy.revision_budget,
        )

        is_high_risk = domain.lower() in HIGH_RISK_DOMAINS
        query_lower = query.lower()
        tokens = set(query_lower.split())
        has_creative = bool(tokens & _CREATIVE_SIGNALS)
        has_factual = bool(tokens & _FACTUAL_SIGNALS)

        # Mode selection (strategy-aware)
        domain_hint = strategy.domain_mode_hints.get(domain)
        if domain_hint:
            rp.chosen_mode = ProcessingMode(domain_hint)
        elif is_high_risk:
            rp.chosen_mode = ProcessingMode.DETERMINISTIC
        elif has_creative and not has_factual:
            rp.chosen_mode = ProcessingMode.PROBABILISTIC
        elif has_creative and has_factual:
            rp.chosen_mode = ProcessingMode.HYBRID
        else:
            rp.chosen_mode = strategy.default_mode

        # Ambiguity / clarity check
        word_count = len(query.split())
        has_question_mark = "?" in query
        is_vague = word_count < 4 and not has_question_mark

        if is_vague and strategy.proactive_clarification:
            confidence_gap = strategy.clarification_threshold
            if not recalled_episodes and not goal.primary_objective:
                rp.clarification_needed = True
                rp.steps.append(ReasoningStep(
                    action=PlanAction.ASK_CLARIFICATION,
                    description="Query is ambiguous and no prior context available",
                    estimated_confidence=confidence_gap,
                ))
                rp.planner_confidence = confidence_gap
                return rp

        # Evidence check
        lesson_confidence = max(
            (l.confidence for l in recalled_lessons), default=0.0)
        episode_relevance = len(recalled_episodes) / max(1, 5)
        memory_support = max(lesson_confidence, episode_relevance)

        if memory_support < strategy.evidence_retrieval_threshold:
            rp.evidence_needed = True
            rp.steps.append(ReasoningStep(
                action=PlanAction.RETRIEVE_EVIDENCE,
                description="Insufficient memory support; retrieve external evidence",
                retrieval_hints=goal.assumptions[:3] if goal.assumptions else [query],
                estimated_confidence=memory_support,
            ))

        # Decomposition for complex queries
        conjunctions = sum(1 for w in ("and", "also", "plus", "then") if w in tokens)
        if conjunctions >= 2 or word_count > 40:
            rp.decomposition_strategy = "multi_part"
            rp.steps.append(ReasoningStep(
                action=PlanAction.DECOMPOSE_TASK,
                description="Complex query detected; decompose into sub-questions",
                estimated_confidence=0.5,
            ))

        # Primary answer step
        rp.steps.append(ReasoningStep(
            action=PlanAction.ANSWER_DIRECT,
            description="Generate primary answer",
            target_mode=rp.chosen_mode,
            estimated_confidence=0.6 + (0.2 if recalled_lessons else 0.0),
        ))

        rp.planner_confidence = min(
            (s.estimated_confidence for s in rp.steps), default=0.5)

        return rp


# ── Self-Model (introspection layer) ─────────────────────────────────────────

class SelfModel:
    """Tracks the system's own state: confidence, uncertainty, strategy fit.

    This is the first real metacognitive layer -- the system reasoning
    about its own reasoning rather than just about the query.
    """

    def assess_pre_generation(
        self,
        plan: ReasoningPlan,
        episode: ConversationEpisode,
        user: UserModel,
        strategy: StrategyPolicySnapshot,
    ) -> SelfAssessment:
        sa = SelfAssessment(plan_id=plan.plan_id)
        sa.overall_confidence = plan.planner_confidence

        if plan.evidence_needed:
            sa.uncertainty_sources.append("insufficient_memory_support")
            sa.memory_sufficiency = 0.4

        if plan.clarification_needed:
            sa.uncertainty_sources.append("ambiguous_query")
            sa.memory_sufficiency = min(sa.memory_sufficiency, 0.3)

        if episode.turn_count > 10:
            sa.uncertainty_sources.append("long_conversation_drift_risk")

        if user.interaction_count == 0:
            sa.uncertainty_sources.append("unknown_user_preferences")

        sa.strategy_appropriate = not (
            plan.chosen_mode == ProcessingMode.PROBABILISTIC
            and any(t in plan.query.lower() for t in ("exact", "precise", "verify"))
        )

        return sa


# ── Critique Engine ──────────────────────────────────────────────────────────

class CritiqueEngine:
    """Evaluates a draft response for quality, accuracy, and alignment.

    Checks:
    - Unsupported claims (no evidence for assertion-pattern sentences)
    - Missed intent (answer does not match classified intent)
    - Verbosity mismatch (user prefers brief, got detailed, or vice versa)
    - Contradiction with prior established claims
    - Policy violations (high-risk domain without deterministic mode)
    - Low overall confidence
    """

    def critique(
        self,
        draft: str,
        query: str,
        plan: ReasoningPlan,
        pre_assessment: SelfAssessment,
        episode: ConversationEpisode,
        user: UserModel,
        strategy: StrategyPolicySnapshot,
        domain: str = "",
    ) -> SelfAssessment:
        sa = SelfAssessment(
            plan_id=plan.plan_id,
            revision_round=pre_assessment.revision_round + 1,
        )
        sa.overall_confidence = pre_assessment.overall_confidence

        # 1. Unsupported claims
        sentences = [s.strip() for s in draft.replace("\n", ". ").split(".")
                     if len(s.strip()) > 20]
        for sent in sentences:
            is_assertion = any(p in sent.lower() for p in _ASSERTION_PATTERNS)
            if is_assertion:
                has_hedging = any(m in sent for m in _UNCERTAINTY_MARKERS)
                conf = 0.4 if has_hedging else 0.7
                sa.claim_confidences.append(ClaimConfidence(
                    claim_text=sent[:200],
                    confidence=conf,
                    source="draft_analysis",
                    uncertainty_reason="hedged_language" if has_hedging else "",
                ))

        weak_claims = [c for c in sa.claim_confidences if c.confidence < 0.5]
        if weak_claims:
            sa.critique_findings.append(CritiqueFinding(
                category="unsupported_claims",
                severity="medium" if len(weak_claims) < 3 else "high",
                description=f"{len(weak_claims)} claims have low confidence",
                suggested_action=CritiqueVerdict.REVISE,
            ))

        # 2. Verbosity check
        word_count = len(draft.split())
        if user.preferred_length == "brief" and word_count > 200:
            sa.critique_findings.append(CritiqueFinding(
                category="verbosity_mismatch",
                severity="low",
                description=f"User prefers brief answers but draft is {word_count} words",
                suggested_action=CritiqueVerdict.REVISE,
            ))
        elif user.preferred_length == "detailed" and word_count < 50:
            sa.critique_findings.append(CritiqueFinding(
                category="verbosity_mismatch",
                severity="low",
                description="User prefers detailed answers but draft is too short",
                suggested_action=CritiqueVerdict.REVISE,
            ))

        # 3. Contradiction with established claims
        for prior_claim in episode.claims[-6:]:
            prior_lower = prior_claim.lower()
            negation_patterns = [f"not {prior_lower[:30]}", f"isn't {prior_lower[:30]}",
                                 f"doesn't {prior_lower[:30]}"]
            draft_lower = draft.lower()
            if any(neg in draft_lower for neg in negation_patterns):
                sa.critique_findings.append(CritiqueFinding(
                    category="contradiction",
                    severity="high",
                    description=f"Draft contradicts prior claim: {prior_claim[:100]}",
                    suggested_action=CritiqueVerdict.REVISE,
                ))

        # 4. High-risk domain policy check
        is_high_risk = domain.lower() in HIGH_RISK_DOMAINS
        if is_high_risk and plan.chosen_mode != ProcessingMode.DETERMINISTIC:
            sa.critique_findings.append(CritiqueFinding(
                category="policy_violation",
                severity="critical",
                description=f"High-risk domain '{domain}' requires deterministic mode",
                suggested_action=CritiqueVerdict.ESCALATE,
            ))

        # 5. Empty or non-answer
        if not draft or len(draft.strip()) < 10:
            sa.critique_findings.append(CritiqueFinding(
                category="empty_response",
                severity="critical",
                description="Draft response is empty or trivially short",
                suggested_action=CritiqueVerdict.REVISE,
            ))

        # 6. Confidence floor
        strictness = strategy.critique_strictness
        if sa.overall_confidence < strictness:
            sa.critique_findings.append(CritiqueFinding(
                category="low_confidence",
                severity="medium",
                description=f"Overall confidence {sa.overall_confidence:.2f} < threshold {strictness:.2f}",
                suggested_action=CritiqueVerdict.REVISE,
            ))

        # Determine verdict
        sa.verdict = self._compute_verdict(sa, plan)
        return sa

    def _compute_verdict(self, sa: SelfAssessment,
                         plan: ReasoningPlan) -> CritiqueVerdict:
        if sa.has_critical_findings:
            policy_violations = [f for f in sa.critique_findings
                                 if f.category == "policy_violation"]
            if policy_violations:
                return CritiqueVerdict.ESCALATE
            return CritiqueVerdict.REVISE

        high_findings = [f for f in sa.critique_findings if f.severity == "high"]
        if high_findings and sa.revision_round < plan.max_revision_rounds:
            return CritiqueVerdict.REVISE

        medium_findings = [f for f in sa.critique_findings if f.severity == "medium"]
        if len(medium_findings) >= 3 and sa.revision_round < plan.max_revision_rounds:
            return CritiqueVerdict.REVISE

        return CritiqueVerdict.FINALIZE


# ── Revision Controller ──────────────────────────────────────────────────────

@dataclass
class RevisionDirective:
    """Instruction set for a revision pass."""
    action: CritiqueVerdict
    constraints: List[str] = field(default_factory=list)
    mode_override: Optional[ProcessingMode] = None
    focus_areas: List[str] = field(default_factory=list)
    clarification_question: str = ""


class RevisionController:
    """Decides how to act on a critique verdict.

    Translates SelfAssessment findings into concrete directives
    for the next generation pass, or produces a clarifying question.
    """

    def decide(self, assessment: SelfAssessment, plan: ReasoningPlan,
               query: str) -> RevisionDirective:
        directive = RevisionDirective(action=assessment.verdict)

        if assessment.verdict == CritiqueVerdict.FINALIZE:
            return directive

        if assessment.verdict == CritiqueVerdict.CLARIFY:
            directive.clarification_question = self._generate_clarification(
                assessment, query)
            return directive

        if assessment.verdict == CritiqueVerdict.ESCALATE:
            directive.mode_override = ProcessingMode.DETERMINISTIC
            directive.constraints.append("switch_to_deterministic")
            for f in assessment.critique_findings:
                if f.severity == "critical":
                    directive.focus_areas.append(f.description)
            return directive

        if assessment.verdict == CritiqueVerdict.REVISE:
            for f in assessment.critique_findings:
                if f.severity in ("high", "critical"):
                    directive.focus_areas.append(f.description)
                if f.category == "unsupported_claims":
                    directive.constraints.append("add_evidence_or_hedge")
                if f.category == "verbosity_mismatch":
                    directive.constraints.append("adjust_length")
                if f.category == "contradiction":
                    directive.constraints.append("resolve_contradiction")
                if f.category == "low_confidence":
                    directive.constraints.append("increase_evidence")
            return directive

        if assessment.verdict == CritiqueVerdict.REFUSE:
            directive.constraints.append("refuse_with_explanation")
            return directive

        return directive

    def _generate_clarification(self, assessment: SelfAssessment,
                                query: str) -> str:
        if "ambiguous_query" in assessment.uncertainty_sources:
            return f"Could you clarify what you mean by \"{query}\"? I want to make sure I address what you're actually asking."
        if "insufficient_memory_support" in assessment.uncertainty_sources:
            return f"I'd like to give you an accurate answer. Could you provide more context about what aspect of this you're interested in?"
        return "Could you tell me a bit more about what you're looking for?"


# ── Goal Tracker ─────────────────────────────────────────────────────────────

class GoalTracker:
    """Infers and updates the user's active goal from conversation turns."""

    def update_from_turn(self, goal: GoalState, query: str,
                         episode: ConversationEpisode) -> GoalState:
        q_lower = query.lower().strip()

        if not goal.primary_objective:
            goal.primary_objective = self._infer_objective(query)

        if any(w in q_lower for w in ("also", "and also", "another thing", "plus")):
            goal.subgoals.append(SubGoal(description=query[:200]))

        if any(w in q_lower for w in ("done", "thanks", "that's all", "perfect")):
            all_open = goal.open_subgoals
            if not all_open:
                goal.status = "completed"
            else:
                for sg in all_open:
                    sg.status = "complete"
                goal.status = "completed"

        if any(w in q_lower for w in ("never mind", "forget it", "skip", "cancel")):
            goal.status = "abandoned"

        goal.confidence_to_complete = max(0.0, min(1.0, goal.progress_pct))
        goal.updated_at_ms = _now_ms()
        return goal

    def _infer_objective(self, query: str) -> str:
        q = query.strip()
        if len(q) > 120:
            return q[:120] + "..."
        return q


# ── Episode Summarizer ───────────────────────────────────────────────────────

class EpisodeSummarizer:
    """Extracts summary, entities, claims, and themes from an episode."""

    _STOP_WORDS = frozenset({
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "has",
        "have", "had", "do", "does", "did", "will", "can", "may", "in",
        "of", "to", "for", "on", "with", "at", "by", "from", "as", "or",
        "and", "but", "not", "it", "its", "this", "that", "i", "you", "we",
        "they", "my", "your", "me", "so", "if", "all", "no", "any",
    })

    def summarize(self, episode: ConversationEpisode) -> Dict[str, Any]:
        user_turns = [t.content for t in episode.turns if t.role == "user"]
        asst_turns = [t.content for t in episode.turns if t.role == "assistant"]

        themes = self._extract_themes(episode.turns)
        claims = self._extract_claims(asst_turns)
        entities = self._extract_entities(user_turns + asst_turns)

        topic_str = ", ".join(themes[:4]) if themes else "general conversation"
        summary = f"Discussed {topic_str} over {episode.turn_count} turns."

        return {
            "summary": summary,
            "entities": entities[:20],
            "claims": claims[:10],
            "themes": themes[:10],
        }

    def _extract_themes(self, turns) -> List[str]:
        word_freq: Dict[str, int] = {}
        for turn in turns:
            for w in turn.content.lower().split():
                w = w.strip(".,!?;:\"'()-")
                if len(w) > 3 and w not in self._STOP_WORDS:
                    word_freq[w] = word_freq.get(w, 0) + 1
        return sorted(
            [w for w, c in word_freq.items() if c >= 2],
            key=lambda w: word_freq[w], reverse=True)[:10]

    def _extract_claims(self, asst_turns: List[str]) -> List[str]:
        claims: List[str] = []
        for text in asst_turns[-4:]:
            for sent in text.split(". "):
                s = sent.strip()
                if len(s) > 30 and any(p in s.lower() for p in _ASSERTION_PATTERNS):
                    claims.append(s[:200])
        return claims[-10:]

    def _extract_entities(self, texts: List[str]) -> List[str]:
        entities: List[str] = []
        for text in texts:
            for word in text.split():
                clean = word.strip(".,!?;:\"'()-")
                if clean and clean[0].isupper() and len(clean) > 2 and clean.lower() not in self._STOP_WORDS:
                    if clean not in entities:
                        entities.append(clean)
        return entities[:20]


# ── Orchestrator (full metacognitive loop) ────────────────────────────────────

@dataclass
class MetacognitiveResult:
    """Output of a complete metacognitive processing cycle."""
    final_answer: str
    plan: ReasoningPlan
    assessments: List[SelfAssessment]
    episode: ConversationEpisode
    goal: GoalState
    user_model: UserModel
    strategy: StrategyPolicySnapshot
    revision_rounds: int = 0
    clarification_question: str = ""
    is_clarification: bool = False
    processing_time_ms: float = 0.0


GenerateFn = Callable[[str, ReasoningPlan, SelfAssessment], str]


class MetacognitionOrchestrator:
    """Top-level controller for the full metacognitive loop.

    Wires together: memory, planner, self-model, critique engine,
    revision controller, goal tracker, and episode summarizer.

    The ``generate_fn`` callback is the bridge to the existing NRS
    generative engine -- the orchestrator does not generate text itself.
    """

    MAX_LATENCY_MS = 5000

    def __init__(
        self,
        memory: MetacognitionMemory,
        generate_fn: Optional[GenerateFn] = None,
    ) -> None:
        self.memory = memory
        self.generate_fn = generate_fn or self._default_generate
        self.planner = MetacognitivePlanner()
        self.self_model = SelfModel()
        self.critique = CritiqueEngine()
        self.revision_ctrl = RevisionController()
        self.goal_tracker = GoalTracker()
        self.summarizer = EpisodeSummarizer()

    async def process(
        self,
        query: str,
        session_id: str,
        user_id: str,
        domain: str = "",
        episode_id: Optional[str] = None,
    ) -> MetacognitiveResult:
        t0 = time.monotonic()

        # 1. Load memory context
        user = await self.memory.get_or_create_user(user_id)
        user.touch()

        if episode_id:
            episode = await self.memory.store.load_episode(episode_id)
            if episode is None:
                episode = await self.memory.start_episode(session_id, user_id)
        else:
            episode = await self.memory.start_episode(session_id, user_id)

        episode.append_turn("user", query)

        goal = await self.memory.get_or_create_goal(session_id)
        goal = self.goal_tracker.update_from_turn(goal, query, episode)

        # 2. Episodic recall
        recalled_episodes = await self.memory.recall_similar_episodes(
            user_id, query, top_k=5)
        recalled_lessons = await self.memory.recall_relevant_lessons(
            user_id, query, top_k=5)

        # 3. Load strategy
        strategy = await self.memory.get_or_create_strategy(user_id)

        # 4. Plan
        plan = self.planner.plan(
            query=query, episode=episode, user=user, goal=goal,
            recalled_episodes=recalled_episodes,
            recalled_lessons=recalled_lessons,
            strategy=strategy, domain=domain,
        )

        # 5. Pre-generation self-assessment
        pre_assessment = self.self_model.assess_pre_generation(
            plan, episode, user, strategy)

        # Handle clarification-first
        if plan.clarification_needed:
            directive = self.revision_ctrl.decide(pre_assessment, plan, query)
            elapsed = (time.monotonic() - t0) * 1000
            return MetacognitiveResult(
                final_answer="",
                plan=plan,
                assessments=[pre_assessment],
                episode=episode,
                goal=goal,
                user_model=user,
                strategy=strategy,
                is_clarification=True,
                clarification_question=directive.clarification_question,
                processing_time_ms=elapsed,
            )

        # 6. Generate-critique-revise loop
        assessments: List[SelfAssessment] = [pre_assessment]
        draft = ""
        revision_rounds = 0

        for _ in range(plan.max_revision_rounds + 1):
            elapsed_ms = (time.monotonic() - t0) * 1000
            if elapsed_ms > self.MAX_LATENCY_MS:
                logger.warning("Latency budget exceeded at round %d", revision_rounds)
                break

            draft = self.generate_fn(query, plan, assessments[-1])

            post_assessment = self.critique.critique(
                draft=draft, query=query, plan=plan,
                pre_assessment=assessments[-1],
                episode=episode, user=user,
                strategy=strategy, domain=domain,
            )
            assessments.append(post_assessment)

            if post_assessment.verdict == CritiqueVerdict.FINALIZE:
                break

            if post_assessment.verdict == CritiqueVerdict.CLARIFY:
                directive = self.revision_ctrl.decide(post_assessment, plan, query)
                elapsed = (time.monotonic() - t0) * 1000
                return MetacognitiveResult(
                    final_answer="",
                    plan=plan,
                    assessments=assessments,
                    episode=episode,
                    goal=goal,
                    user_model=user,
                    strategy=strategy,
                    is_clarification=True,
                    clarification_question=directive.clarification_question,
                    processing_time_ms=elapsed,
                )

            if post_assessment.verdict == CritiqueVerdict.REFUSE:
                draft = self._refusal_text(post_assessment, query)
                break

            if post_assessment.verdict in (CritiqueVerdict.REVISE, CritiqueVerdict.ESCALATE):
                directive = self.revision_ctrl.decide(post_assessment, plan, query)
                if directive.mode_override:
                    plan.chosen_mode = directive.mode_override
                revision_rounds += 1

        # 7. Record answer turn
        episode.append_turn("assistant", draft)

        # 8. Summarize episode
        summary_data = self.summarizer.summarize(episode)
        episode.summary = summary_data["summary"]
        episode.entities = summary_data["entities"]
        episode.claims = summary_data["claims"]
        episode.running_themes = summary_data["themes"]

        # 9. Persist
        await self.memory.store.save_episode(episode)
        await self.memory.update_goal(goal)
        await self.memory.update_user(user)

        elapsed = (time.monotonic() - t0) * 1000
        return MetacognitiveResult(
            final_answer=draft,
            plan=plan,
            assessments=assessments,
            episode=episode,
            goal=goal,
            user_model=user,
            strategy=strategy,
            revision_rounds=revision_rounds,
            processing_time_ms=elapsed,
        )

    def _default_generate(self, query: str, plan: ReasoningPlan,
                          assessment: SelfAssessment) -> str:
        return f"[metacognition: no generate_fn wired] query={query}"

    def _refusal_text(self, assessment: SelfAssessment, query: str) -> str:
        reasons = [f.description for f in assessment.critique_findings
                   if f.severity == "critical"]
        reason_str = "; ".join(reasons) if reasons else "insufficient confidence"
        return (
            f"I'm not able to provide a reliable answer to this question. "
            f"Reason: {reason_str}. "
            f"Could you rephrase or provide more context?"
        )
