"""The back-of-envelope capacity model: its arithmetic, its direction, and that the committed numbers are current."""
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import capacity
from capacity import Assumptions, estimate, report

ROOT = Path(__file__).resolve().parents[2]
BASE = Assumptions()


def test_the_base_scenario_arithmetic():
    e = estimate(BASE)
    assert e["interviews_total"] == 75_000  # 50,000 experts x 1.5 topics
    assert e["interviews_per_day"] == pytest.approx(833.33, abs=0.01)  # over 90 days
    assert round(e["concurrent_interviews_peak"]) == 109  # 833/16 h x 5 peak x 25 min / 60
    assert e["questions_needed_per_subdomain"] == pytest.approx(65)  # 2,500 interviews x 5.2 questions / 200 showings
    assert e["bank_survives"] == 0  # 24 questions per topic is not enough at this scale
    assert e["llm_tokens_per_interview"] == pytest.approx(5.2 * 2 * 1_200 + 15_000)
    assert e["pay_gbp_backfill"] == pytest.approx(75_000 * 25 / 60 * 9)


def test_every_estimate_is_a_finite_non_negative_number():
    assert all(math.isfinite(v) and v >= 0 for v in estimate(BASE).values())


@pytest.mark.parametrize("cap_low, cap_high", [(50, 100), (200, 400), (400, 2_000)])
def test_a_higher_exposure_cap_never_needs_more_questions(cap_low, cap_high):
    low, high = estimate(replace(BASE, exposure_cap=cap_low)), estimate(replace(BASE, exposure_cap=cap_high))
    assert high["questions_needed_per_subdomain"] <= low["questions_needed_per_subdomain"]
    assert high["bank_survives"] >= low["bank_survives"]


@pytest.mark.parametrize("items", [24, 48, 65, 100])
def test_a_larger_bank_never_needs_more_questions_and_never_fails_where_a_smaller_one_holds(items):
    small, large = estimate(replace(BASE, bank_items_per_subdomain=items)), estimate(replace(BASE, bank_items_per_subdomain=items + 24))
    assert large["questions_needed_per_subdomain"] <= small["questions_needed_per_subdomain"]
    assert large["showings_per_question"] < small["showings_per_question"]
    assert large["bank_survives"] >= small["bank_survives"]


def test_more_experts_scale_the_load_linearly():
    double = estimate(replace(BASE, experts_to_verify=2 * BASE.experts_to_verify))
    base = estimate(BASE)
    for key in ("interviews_per_day", "concurrent_interviews_peak", "reviews_per_day", "questions_needed_per_subdomain"):
        assert double[key] == pytest.approx(2 * base[key])


def test_the_report_says_when_the_bank_does_not_hold_and_when_it_does():
    assert "does NOT hold" in report(BASE, estimate(BASE))
    big_bank = replace(BASE, bank_items_per_subdomain=80)
    assert "holds" in report(big_bank, estimate(big_bank)) and "does NOT hold" not in report(big_bank, estimate(big_bank))


def test_the_committed_capacity_files_are_what_the_script_produces(tmp_path, monkeypatch, capsys):
    """The write-up quotes results/capacity.*: they must not drift from the code."""
    monkeypatch.setattr(capacity, "OUT", tmp_path)
    capacity.main()
    assert (tmp_path / "capacity.md").read_text(encoding="utf-8") == (ROOT / "results" / "capacity.md").read_text(encoding="utf-8")
    fresh, committed = json.loads((tmp_path / "capacity.json").read_text()), json.loads((ROOT / "results" / "capacity.json").read_text())
    assert fresh["assumptions"] == committed["assumptions"] == asdict(BASE)
    assert fresh["estimate"] == pytest.approx(committed["estimate"])
    assert "does NOT hold" in capsys.readouterr().out
