"""Decision lane (tier + claim check) and routing lane, kept apart by design."""
import inspect

import numpy as np
import pytest

from adaptive_interview.decision import MAX_INTERVIEW_TIER, decide, route
from adaptive_interview.measurement import RatingScaleModel, prior
from adaptive_interview.schemas import TIERS, Claim

M = RatingScaleModel()  # cuts at about 0.10 / 1.10 / 2.10


def certain(theta: float) -> np.ndarray:
    """A posterior concentrated at theta (sd 0.05): the decision is then unambiguous."""
    return prior(M, mean=theta, sd=0.05)


@pytest.mark.parametrize(("theta", "tier", "status"), [
    (-2.0, 0, "not_yet_verified"),
    (0.6, 1, "provisional"),
    (1.6, 2, "provisional"),
    (3.5, 2, "provisional"),  # clears the expert cut, but the interview certifies at most advanced
])
def test_tier_is_the_highest_cut_cleared_capped_at_advanced(theta, tier, status):
    d = decide(M, certain(theta))
    assert (d.tier, d.tier_name, d.status) == (tier, TIERS[tier], status)
    assert d.determined


def test_the_cap_is_a_parameter_with_advanced_as_default():
    assert MAX_INTERVIEW_TIER == 2
    assert decide(M, certain(3.5), max_tier=3).tier == 3


def test_an_incomplete_interview_is_marked_and_never_rejected():
    d = decide(M, certain(1.6), incomplete=True)
    assert d.status == "incomplete"
    statuses = {decide(M, certain(t)).status for t in np.linspace(-3, 3, 13)}
    assert "rejected" not in statuses | set(TIERS)


def test_the_threshold_dial_never_places_higher_when_stricter():
    post = prior(M, mean=1.3, sd=0.4)
    tiers = [decide(M, post, thr).tier for thr in (0.5, 0.7, 0.8, 0.9, 0.95)]
    assert tiers == sorted(tiers, reverse=True) and tiers[0] > tiers[-1]


def test_an_uncertain_posterior_is_not_determined():
    assert not decide(M, prior(M, mean=1.1, sd=1.0)).determined


@pytest.mark.parametrize(("theta", "declared", "check", "gap"), [
    (1.6, 2, "consistent", 0),
    (1.6, 3, "consistent", 0),  # an expert claim is checked only up to what the interview can certify
    (-2.0, 2, "below_claim", -2),
    (1.6, 1, "above_claim", 1),
    (0.6, 1, "consistent", 0),
])
def test_claim_check(theta, declared, check, gap):
    d = decide(M, certain(theta), claim=Claim("ml_evaluation", declared))
    assert (d.claim_check, d.tier_gap) == (check, gap)


def test_the_claim_check_is_inconclusive_without_enough_evidence():
    assert decide(M, prior(M, mean=1.1, sd=1.0), claim=Claim("x", 2)).claim_check == "inconclusive"
    assert decide(M, certain(-2.0), claim=Claim("x", 2), incomplete=True).claim_check == "inconclusive"


@pytest.mark.parametrize("claim", [None, Claim("ml_evaluation", None)])
def test_no_claim(claim):
    d = decide(M, certain(1.6), claim=claim)
    assert (d.claim_check, d.tier_gap) == ("no_claim", None)


def test_the_claim_never_changes_the_tier():
    post = prior(M, mean=0.9, sd=0.5)
    assert len({decide(M, post, claim=Claim("x", t)).tier for t in (None, 1, 2, 3)}) == 1


def test_decide_has_no_input_for_suspicion_signals():
    """Boundary 4: integrity flags can route a case to a person but can never move a tier."""
    params = set(inspect.signature(decide).parameters)
    assert params == {"model", "post", "threshold", "claim", "incomplete", "max_tier"}
    assert not params & {"flags", "review_flags", "signals", "integrity", "text", "answers", "cv"}


@pytest.mark.parametrize(("flags", "incomplete", "lane"), [
    ((), False, "automatic"),
    (("aberrant_score:t1.L2",), False, "human_review"),
    (("instructions_in_answer",), False, "human_review"),
    ((), True, "human_review"),
])
def test_routing(flags, incomplete, lane):
    assert route(decide(M, certain(1.6), incomplete=incomplete), flags) == lane
