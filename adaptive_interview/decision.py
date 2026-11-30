"""Decision: provisional tier with conservative rounding.

Deliberately takes no integrity signals and no answer text: suspicion can only route a case
to a human (it lives in InterviewRecord.review_flags), it never moves the tier.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from .measurement import RatingScaleModel, p_above
from .schemas import TIERS, Claim, LevelDecision

MAX_INTERVIEW_TIER = 2  # "advanced": six questions cannot certify "expert"; that needs the trial period


def decide(model: RatingScaleModel, post: np.ndarray, threshold: float = 0.8, claim: Claim | None = None,
           incomplete: bool = False, max_tier: int = MAX_INTERVIEW_TIER) -> LevelDecision:
    p = p_above(model, post)
    tier = min(sum(1 for x in p if x > threshold), max_tier)  # cuts increase: "highest tier above threshold"
    determined = all(x > threshold or x < 1 - threshold for x in p[:max_tier])
    status: Literal["provisional", "not_yet_verified", "incomplete"]
    if incomplete:
        status = "incomplete"
    else:
        status = "provisional" if tier >= 1 else "not_yet_verified"
    if claim is None or claim.declared_tier is None:
        check, gap = "no_claim", None
    else:
        target = min(claim.declared_tier, max_tier)  # an "expert" claim is checked up to what we can certify
        gap = tier - target
        p_claim = p[target - 1] if target >= 1 else 1.0
        if incomplete:
            check = "inconclusive"
        elif tier > target:
            check = "above_claim"
        elif p_claim > threshold:
            check = "consistent"
        elif p_claim < 1 - threshold:
            check = "below_claim"  # confident the candidate is below the claimed tier
        else:
            check = "inconclusive"
    return LevelDecision(tier=tier, tier_name=TIERS[tier], status=status, determined=determined,
                         threshold=threshold, p_above=tuple(round(x, 4) for x in p),  # type: ignore[arg-type]
                         claim_check=check, tier_gap=gap)  # type: ignore[arg-type]


def route(decision: LevelDecision, review_flags: tuple[str, ...]) -> str:
    """The second lane. Suspicion never changes the tier; it only decides who looks at the case next."""
    if review_flags or decision.status == "incomplete":
        return "human_review"
    return "automatic"
