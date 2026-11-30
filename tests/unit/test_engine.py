"""Each test pins one promise of the design."""
import ast
from pathlib import Path

import numpy as np

from adaptive_interview.decision import decide
from adaptive_interview.engine import EngineConfig, Interview, run_interview
from adaptive_interview.measurement import RatingScaleModel, prior, update
from adaptive_interview.schemas import Claim, Response, Score

V = "test"


def answer_all(interview, value):
    while (item := interview.next_item()) is not None:
        interview.submit(item, Score.ok(value, V))
    return interview


def test_posterior_is_normalised_and_good_answers_raise_theta():
    m = RatingScaleModel()
    post = prior(m)
    means = []
    for _ in range(3):
        post = update(m, post, level=2, score=3)
        means.append(float((m.grid * post).sum()))
    assert np.isclose(post.sum(), 1.0)
    assert means == sorted(means) and means[0] > 0


def test_cuts_are_criterion_based_and_increasing():
    m = RatingScaleModel()
    cuts = m.cuts()
    assert np.all(np.diff(cuts) > 0)
    for k, c in zip((1, 2, 3), cuts, strict=True):  # the expected score on a level-k item is 2 at its cut
        assert abs(float(m.expected_score(c, k)[0]) - 2.0) < 1e-2


def test_claim_routes_but_never_scores(bank):
    inflated = Interview(bank, Claim("ml_evaluation", declared_tier=3))
    modest = Interview(bank, Claim("ml_evaluation", declared_tier=None))
    assert np.allclose(inflated.posterior(), modest.posterior())  # same prior for everyone
    assert inflated.next_item().level == 3 and modest.next_item().level == 1  # only the start differs
    item = next(it for it in bank.items if it.level == 2)
    for iv in (inflated, modest):  # same evidence -> same posterior and same tier
        iv._pending = item
        iv.submit(item, Score.ok(2, V))
    assert np.allclose(inflated.posterior(), modest.posterior())
    assert inflated.decision().tier == modest.decision().tier
    assert inflated.decision().claim_check == "inconclusive"  # one answer is not evidence against a claim
    assert modest.decision().claim_check == "no_claim"


def test_stop_rule_respects_min_and_max(bank):
    clear = answer_all(Interview(bank, Claim("ml_evaluation", 1)), 0)  # clearly a novice: stops early
    assert clear.stop_reason == "determined" and len(clear.record().turns) == 4  # but never before min_items
    full = answer_all(Interview(bank, Claim("ml_evaluation", 1), config=EngineConfig(early_stop=False)), 2)
    assert full.stop_reason == "max_items" and len(full.record().turns) == 6  # never more than max_items


def test_judge_failure_is_missing_data_not_zero(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1))
    before = iv.posterior()
    iv.submit(iv.next_item(), Score.failed("timeout", V))
    assert np.allclose(before, iv.posterior())  # untouched, not updated as a 0
    iv.submit(iv.next_item(), Score.failed("bad json", V, status="invalid"))
    assert iv.next_item() is None and iv.stop_reason == "judge_failures"
    assert iv.decision().status == "incomplete"


def test_a_judge_that_raises_does_not_crash_the_interview(bank):
    class Exploding:
        version = "boom"

        def score(self, item, response):
            raise RuntimeError("provider down")

    rec = run_interview(Interview(bank, Claim("ml_evaluation", 1)), lambda it: Response(it.id, "x"), Exploding())
    assert rec.stop_reason == "judge_failures" and all(t.score.status == "failed" for t in rec.turns)


def test_conservative_rounding_and_threshold_dial():
    m = RatingScaleModel()
    post = prior(m)
    for lvl, s in [(1, 3), (2, 2), (2, 3), (2, 2), (3, 1)]:
        post = update(m, post, lvl, s)
    d80, d95 = decide(m, post, 0.8), decide(m, post, 0.95)
    assert d80.tier == sum(p > 0.8 for p in d80.p_above)  # highest tier above the threshold
    assert d95.tier <= d80.tier  # a stricter dial never places higher
    assert "rejected" not in (d80.status, d95.status, d80.tier_name)


def test_one_template_per_interview_and_bank_exhaustion(bank):
    small = type(bank)(bank.version, bank.subdomain, bank.threshold, tuple(it for it in bank.items if it.template_id in {"t0", "t1", "t2"}))
    iv = answer_all(Interview(small, Claim("ml_evaluation", 1)), 2)
    templates = [t.template_id for t in iv.record().turns]
    assert len(templates) == len(set(templates)) == 3
    assert iv.stop_reason == "bank_exhausted" and iv.decision().status == "incomplete"


def test_engine_does_not_know_which_judge_it_uses():
    src = (Path(__file__).parents[2] / "adaptive_interview" / "engine.py").read_text()
    imported = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
    assert not imported & {"judges", "simulate", ".judges", ".simulate"}
    assert all("judges" not in (m or "") and "simulate" not in (m or "") for m in imported)


def test_interview_certifies_at_most_advanced_and_flags_misfit(bank):
    iv = answer_all(Interview(bank, Claim("ml_evaluation", 3)), 3)  # a perfect candidate claiming expert
    d = iv.decision()
    assert d.tier == 2 and d.tier_name == "advanced" and d.claim_check == "consistent"  # expert needs the trial period
    odd = Interview(bank, Claim("ml_evaluation", 2), config=EngineConfig(early_stop=False))
    values = iter([3, 3, 0, 3, 3, 3])  # one score that does not fit the rest (e.g. a judge error): p = 0.02
    while (item := odd.next_item()) is not None:
        odd.submit(item, Score.ok(next(values), V))
    rec = odd.record()
    assert any(f.startswith("aberrant_score") for f in rec.review_flags)
    from adaptive_interview.decision import route
    assert route(rec.decision, rec.review_flags) == "human_review"
