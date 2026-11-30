"""The simulation harness itself: if it is wrong, every number in the study is wrong."""
import numpy as np
import pytest

from adaptive_interview.measurement import RatingScaleModel
from adaptive_interview.schemas import Item, KeyPoint, Response
from adaptive_interview.simulate import SimulatedCandidate, SimulatedJudge, judge_confusion, population

ITEM = Item("t.L2", "t", "ml_evaluation", 2, "q", tuple(KeyPoint(f"K{i}", "x") for i in range(3)))


@pytest.mark.parametrize(("flip", "lenient"), [(0, 0), (0.3, 0), (0, 0.3), (0.2, 0.2), (1, 1)])
def test_the_judge_confusion_matrix_is_a_stochastic_matrix(flip, lenient):
    c = np.asarray(judge_confusion(flip, lenient))
    assert c.shape == (4, 4) and np.all(c >= 0)
    np.testing.assert_allclose(c.sum(axis=1), 1.0)


def test_a_perfect_judge_has_an_identity_confusion_matrix():
    np.testing.assert_allclose(judge_confusion(0, 0), np.eye(4))


def test_a_lenient_judge_only_moves_scores_up():
    c = np.asarray(judge_confusion(0, 0.3))
    assert np.allclose(np.tril(c, -1), 0) and c[3, 3] == 1


def _judge(**kw) -> SimulatedJudge:
    return SimulatedJudge(np.random.default_rng(0), **kw)


def test_the_simulated_judge_reads_the_true_score_when_perfect():
    assert all(_judge().score(ITEM, Response(ITEM.id, "", {"true_score": k})).value == k for k in range(4))


def test_the_simulated_judge_can_fail_be_lenient_and_stays_in_range():
    assert _judge(fail=1.0).score(ITEM, Response(ITEM.id, "", {"true_score": 2})).status == "failed"
    lenient = _judge(lenient=1.0)
    assert lenient.score(ITEM, Response(ITEM.id, "", {"true_score": 1})).value == 2
    assert lenient.score(ITEM, Response(ITEM.id, "", {"true_score": 3})).value == 3  # capped at 3
    noisy = _judge(flip=1.0)
    assert {noisy.score(ITEM, Response(ITEM.id, "", {"true_score": 0})).value for _ in range(50)} <= {0, 1}


def test_simulated_candidates_answer_according_to_their_ability():
    m = RatingScaleModel()
    strong = SimulatedCandidate(3.0, m, np.random.default_rng(0))
    weak = SimulatedCandidate(-3.0, m, np.random.default_rng(0))
    s = [strong.answer(ITEM).meta["true_score"] for _ in range(200)]
    w = [weak.answer(ITEM).meta["true_score"] for _ in range(200)]
    assert set(s) | set(w) <= {0, 1, 2, 3} and np.mean(s) > 2.5 > 0.5 > np.mean(w)


def test_a_template_offset_makes_an_item_harder():
    m = RatingScaleModel()
    plain = SimulatedCandidate(0.5, m, np.random.default_rng(1))
    harder = SimulatedCandidate(0.5, m, np.random.default_rng(1), {"t": 1.5})
    assert np.mean([harder.answer(ITEM).meta["true_score"] for _ in range(300)]) < \
        np.mean([plain.answer(ITEM).meta["true_score"] for _ in range(300)])


def test_populations():
    rng = np.random.default_rng(0)
    assert population("normal", 500, rng).shape == (500,)
    bimodal = population("bimodal", 2000, rng)
    assert np.mean(bimodal < 0.3) == pytest.approx(0.5, abs=0.06)  # two clusters, around -0.8 and 1.5
    with pytest.raises(ValueError, match="unknown population"):
        population("uniform", 10, rng)
