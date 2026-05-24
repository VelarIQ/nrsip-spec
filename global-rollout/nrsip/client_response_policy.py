from __future__ import annotations

from dataclasses import dataclass


DEFAULT_WITHHELD_MESSAGE = (
    "I can't return a reliable answer for that request yet. "
    "The response was withheld because it did not meet the client confidence threshold."
)


@dataclass(frozen=True)
class ClientResponseDecision:
    answer: str
    delivered_confidence: float
    observed_confidence: float
    client_visible: bool
    reason: str | None = None


def apply_client_response_policy(
    answer: str,
    observed_confidence: float,
    floor: float,
    withheld_message: str = DEFAULT_WITHHELD_MESSAGE,
) -> ClientResponseDecision:
    observed = float(observed_confidence)
    required = float(floor)
    if observed >= required:
        return ClientResponseDecision(
            answer=answer,
            delivered_confidence=observed,
            observed_confidence=observed,
            client_visible=True,
        )

    return ClientResponseDecision(
        answer=withheld_message,
        delivered_confidence=0.0,
        observed_confidence=observed,
        client_visible=False,
        reason=f"observed confidence {observed:.3f} below floor {required:.3f}",
    )
