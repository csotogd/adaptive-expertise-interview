"""Measurement model: the Rasch rating-scale probabilities and the grid posterior."""
import numpy as np
import pytest

from adaptive_interview.measurement import RatingScaleModel, likelihood, loo_predictive, p_above, prior, summarize, update

M = RatingScaleModel()


def mean(post: np.ndarray) -> float:
    return float((M.grid * post).sum())


@pytest.mark.parametrize("level", range(4))
def test_category_probabilities_form_a_distribution(level):
    p = M.category_probs(M.grid, level)
    assert p.shape == (len(M.grid), 4)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_category_probabilities_are_stable_at_extreme_abilities():
    p = M.category_probs(np.array([-60.0, 60.0]), 0)  # exp() would overflow without the max-shift
    assert np.all(np.isfinite(p))
    assert p[0, 0] > 0.99 and p[1, 3] > 0.99


@pytest.mark.parametrize("level", range(4))
def test_expected_score_increases_with_ability(level):
    assert np.all(np.diff(M.expected_score(M.grid, level)) > 0)


def test_harder_levels_give_lower_expected_scores_at_the_same_ability():
    es = [float(M.expected_score(0.5, lv)[0]) for lv in range(4)]
    assert es == sorted(es, reverse=True)


def test_prior_is_normalised_and_the_same_for_everyone():
    p = prior(M)
    assert np.isclose(p.sum(), 1.0) and abs(mean(p)) < 1e-9
    assert abs(mean(prior(M, mean=1.0)) - 1.0) < 0.01  # only the ablation shifts it (grid truncated at +-4)


def test_an_identity_confusion_matrix_changes_nothing():
    for level in range(4):
        for score in range(4):
            np.testing.assert_allclose(likelihood(M, level, score, np.eye(4)), likelihood(M, level, score))


def test_modelling_a_lenient_judge_discounts_a_top_score():
    lenient = np.eye(4)
    lenient[:3] = [[0.5, 0.5, 0, 0], [0, 0.5, 0.5, 0], [0, 0, 0.5, 0.5]]  # a true k is read as k+1 half the time
    plain, discounted = update(M, prior(M), 2, 3), update(M, prior(M), 2, 3, lenient)
    assert mean(discounted) < mean(plain)


def test_the_order_of_answers_does_not_matter():
    evidence = [(1, 3), (2, 1), (3, 2), (0, 3)]
    forward, backward = prior(M), prior(M)
    for lv, s in evidence:
        forward = update(M, forward, lv, s)
    for lv, s in reversed(evidence):
        backward = update(M, backward, lv, s)
    np.testing.assert_allclose(forward, backward, atol=1e-12)


def test_more_evidence_narrows_the_posterior():
    post, sds = prior(M), []
    for _ in range(5):
        sds.append(summarize(M, post).sd)
        post = update(M, post, 2, 2)
    assert sds == sorted(sds, reverse=True)


def test_probability_of_clearing_a_cut_falls_as_the_cut_rises():
    p = p_above(M, update(M, prior(M), 2, 2))
    assert p[0] >= p[1] >= p[2]


def test_the_interval_is_ordered_and_contains_the_mean():
    s = summarize(M, update(M, update(M, prior(M), 1, 3), 2, 1))
    assert s.ci90[0] < s.mean < s.ci90[1] and s.sd > 0


def test_person_fit_flags_the_score_that_does_not_fit():
    p = loo_predictive(M, [(0, 0), (3, 3), (3, 3), (3, 3)])  # fails a recall item, aces three decide items
    assert int(np.argmin(p)) == 0 and p[0] < 0.001
    assert min(p[1:]) > 0.05


def test_person_fit_flags_nothing_on_consistent_answers():
    assert min(loo_predictive(M, [(1, 2), (2, 2), (2, 1), (1, 3)])) > 0.2
