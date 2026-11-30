"""Statistical checks of the claims in the write-up (slow: run with `make test-all`).

The simulated candidates come from the model the engine assumes, so these check the machinery and the
direction of each design choice, not validity with real experts.
"""
import json
from pathlib import Path

import pytest

from adaptive_interview.engine import EngineConfig
from adaptive_interview.simulate import Scenario, judge_confusion, run_scenario

ROOT = Path(__file__).resolve().parents[2]
N = 400


def run(bank, scenario: Scenario, n: int = N, seed: int = 11) -> dict:
    return {k: v for k, v in run_scenario(bank, scenario, n, seed).items() if k != "rows"}


def test_90_percent_intervals_cover_the_true_ability_about_90_percent_of_the_time(real_bank):
    m = run(real_bank, Scenario("design"))
    assert 0.85 <= m["coverage90"] <= 0.95
    assert 4 <= m["mean_items"] <= 6 and abs(m["bias"]) < 0.1
    assert m["over_placed"] < 0.06  # the expensive error stays rare


def test_the_study_is_reproducible_from_its_seed(real_bank):
    a, b = run(real_bank, Scenario("design"), n=60), run(real_bank, Scenario("design"), n=60)
    assert a == b
    assert a != run(real_bank, Scenario("design"), n=60, seed=12)


def test_modelling_a_lenient_judge_brings_over_placement_back_down(real_bank):
    lenient = run(real_bank, Scenario("lenient", lenient=0.3))
    modelled = run(real_bank, Scenario("modelled", lenient=0.3, config=EngineConfig(judge_confusion=judge_confusion(lenient=0.3))))
    assert modelled["over_placed"] < lenient["over_placed"]


def test_using_the_cv_as_prior_places_more_people_too_high(real_bank):
    design = run(real_bank, Scenario("design"))
    cv_prior = run(real_bank, Scenario("cv", config=EngineConfig(ablation_prior_shift=1.0)))
    assert cv_prior["over_placed"] > design["over_placed"]


def test_scoring_judge_failures_as_zero_biases_ability_down(real_bank):
    missing = run(real_bank, Scenario("missing", fail=0.2))
    as_zero = run(real_bank, Scenario("zero", fail=0.2, fail_as_zero=True))
    assert as_zero["bias"] < missing["bias"] - 0.2 and as_zero["coverage90"] < missing["coverage90"]


@pytest.fixture(scope="module")
def design_rerun(real_bank) -> dict:
    return run(real_bank, Scenario("design: adaptive, threshold 0.80"), n=1000, seed=0)  # evaluate.py's settings


@pytest.mark.parametrize("metric", ["coverage90", "rmse", "bias", "mean_items", "exact_tier", "over_placed", "under_placed",
                                    "undetermined", "flagged_aberrant", "confusion"])
def test_the_published_numbers_are_reproduced_by_the_code(design_rerun, metric):
    """Every number in the documents comes from evaluate.py: re-running the design scenario gives them back exactly."""
    published = json.loads((ROOT / "results" / "metrics.json").read_text())["design"]
    if metric == "confusion":  # counts out of 1,000; allow a few borderline cases to differ across platforms
        assert all(abs(g - e) <= 3 for gr, er in zip(design_rerun[metric], published[metric], strict=True)
                   for g, e in zip(gr, er, strict=True))
    else:  # exact on the machine that produced them; float rounding may differ in the last digit elsewhere
        assert design_rerun[metric] == pytest.approx(published[metric], abs=0.005)
