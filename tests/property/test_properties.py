"""Properties that must hold for ANY input, checked on hundreds of generated cases (hypothesis)."""
import json

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from adaptive_interview.decision import decide
from adaptive_interview.engine import EngineConfig, Interview
from adaptive_interview.judges import LLMJudge, _quoted, render_prompt
from adaptive_interview.measurement import RatingScaleModel, p_above, prior, summarize, update
from adaptive_interview.schemas import Bank, Claim, Item, KeyPoint, Response, Score

M = RatingScaleModel()
ITEM = Item("t.L1", "t", "ml_evaluation", 1, "q", tuple(KeyPoint(f"K{i + 1}", "x") for i in range(3)), critical_error="e")
BANK = Bank("synthetic-0", "ml_evaluation", 0.8,
            tuple(Item(f"t{t}.L{lv}", f"t{t}", "ml_evaluation", lv, "q", ITEM.key_points) for t in range(8) for lv in range(4)))
FAST = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])

answers = st.tuples(st.integers(0, 3), st.integers(0, 3))  # (level, score)
evidence = st.lists(answers, max_size=8)
thresholds = st.floats(0.5, 0.99)


def posterior(ev):
    post = prior(M)
    for level, score in ev:
        post = update(M, post, level, score)
    return post


@FAST
@given(evidence)
def test_the_posterior_is_always_a_proper_distribution(ev):
    post = posterior(ev)
    assert np.all(np.isfinite(post)) and np.all(post >= 0)
    assert np.isclose(post.sum(), 1.0)
    s = summarize(M, post)
    assert s.ci90[0] <= s.mean <= s.ci90[1] and s.sd >= 0


@FAST
@given(evidence)
def test_clearing_a_higher_cut_is_never_more_likely(ev):
    p = p_above(M, posterior(ev))
    assert p[0] >= p[1] >= p[2]


@FAST
@given(evidence, st.integers(0, 3), st.integers(0, 2))
def test_a_better_answer_never_lowers_the_estimate(ev, level, score):
    worse, better = posterior(ev + [(level, score)]), posterior(ev + [(level, score + 1)])
    assert summarize(M, better).mean >= summarize(M, worse).mean


@FAST
@given(evidence, thresholds)
def test_the_tier_is_capped_and_matches_the_threshold_rule(ev, threshold):
    d = decide(M, posterior(ev), threshold)
    assert 0 <= d.tier <= 2
    assert d.tier == min(sum(p > threshold for p in d.p_above), 2)


@FAST
@given(evidence, thresholds, thresholds)
def test_a_stricter_threshold_never_places_higher(ev, t1, t2):
    lo, hi = sorted((t1, t2))
    post = posterior(ev)
    assert decide(M, post, hi).tier <= decide(M, post, lo).tier


@FAST
@given(st.text(max_size=400), st.text(max_size=300))
def test_the_judge_never_raises_whatever_the_model_replies(reply, answer):
    s = LLMJudge(lambda system, user: reply).score(ITEM, Response(ITEM.id, answer))
    assert s.status in {"ok", "invalid", "failed"}
    assert s.value is None or 0 <= s.value <= 3


@FAST
@given(st.dictionaries(st.sampled_from(["key_points_hit", "evidence_quote", "critical_error_quote", "injection_attempt", "x"]),
                       st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=30),
                                 st.lists(st.text(max_size=10), max_size=3),
                                 st.dictionaries(st.text(max_size=3), st.text(max_size=30), max_size=3))),
       st.text(max_size=200))
def test_the_judge_never_raises_on_json_of_the_wrong_shape(out, answer):
    s = LLMJudge(lambda system, user: json.dumps(out)).score(ITEM, Response(ITEM.id, answer))
    assert s.status in {"ok", "invalid", "failed"}


@FAST
@given(st.text(max_size=3500))
def test_the_answer_can_never_close_its_own_tag(answer):
    _, user = render_prompt(ITEM, answer, "ml_evaluation")
    body = user.split("<candidate_answer>", 1)[1].rsplit("</candidate_answer>", 1)[0]
    assert "<" not in body and ">" not in body


@FAST
@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=40, max_size=200), st.data())
def test_any_real_quote_is_accepted(answer, data):
    start = data.draw(st.integers(0, len(answer) - 20))
    quote = answer[start:start + data.draw(st.integers(20, len(answer) - start))]
    if len(" ".join(quote.split())) >= 12:
        assert _quoted(quote, answer)


@FAST
@given(st.integers(0, 10_000), st.sampled_from([None, 1, 2, 3]),
       st.lists(st.one_of(st.none(), st.integers(0, 3)), min_size=6, max_size=8))
def test_any_case_record_rebuilds_the_interview_that_produced_it(seed, claimed, scores):
    """Whatever the seed, claim and scores (None = a judge failure), the stored JSON is enough to rebuild the engine."""
    iv = Interview(BANK, Claim("ml_evaluation", claimed), config=EngineConfig(seed=seed))
    for value in scores:
        if (item := iv.next_item()) is None:
            break
        iv.submit(item, Score.ok(value, "j") if value is not None else Score.failed("timeout", "j"), "answer")
    record = iv.record("c")
    assert Interview.replay(BANK, json.loads(record.to_json())).record("c").to_json() == record.to_json()
