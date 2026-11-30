"""Interview state machine: which question comes next, and what the record keeps."""
import pytest

from adaptive_interview.decision import route
from adaptive_interview.engine import EngineConfig, Interview
from adaptive_interview.schemas import Claim, Score

V = "test-judge"


@pytest.mark.parametrize(("declared", "first_level"), [(None, 1), (0, 0), (1, 1), (2, 2), (3, 3), (7, 3)])
def test_the_claim_only_chooses_where_to_start(bank, declared, first_level):
    assert Interview(bank, Claim("ml_evaluation", declared)).next_item().level == first_level


def test_the_selector_moves_up_after_strong_answers_and_down_after_weak_ones(bank):
    up, down = Interview(bank, Claim("ml_evaluation", 1)), Interview(bank, Claim("ml_evaluation", 1))
    for iv, value in ((up, 3), (down, 0)):
        iv.submit(iv.next_item(), Score.ok(value, V))
    assert up.next_item().level > 1 >= down.next_item().level


def test_next_item_is_idempotent_until_answered(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1))
    first = iv.next_item()
    assert iv.next_item() is first


def test_submitting_an_answer_to_another_item_is_refused(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1))
    iv.next_item()
    with pytest.raises(ValueError, match="next_item"):
        iv.submit(bank.items[-1], Score.ok(2, V))


def test_a_fixed_order_baseline_follows_its_levels(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1), config=EngineConfig(fixed_levels=(1, 2, 1, 2), early_stop=False))
    levels = []
    while (item := iv.next_item()) is not None:
        levels.append(item.level)
        iv.submit(item, Score.ok(3, V))
    assert levels == [1, 2, 1, 2] and iv.stop_reason == "max_items"


def test_the_threshold_comes_from_the_bank_unless_overridden(bank):
    assert Interview(bank, Claim("ml_evaluation", 1)).threshold == bank.threshold
    assert Interview(bank, Claim("ml_evaluation", 1), config=EngineConfig(threshold=0.95)).threshold == 0.95


def test_the_record_keeps_every_version_needed_to_replay_a_decision(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1))
    iv.submit(iv.next_item(), Score.ok(2, "judge-a", flags=("instructions_in_answer",)))
    iv.submit(iv.next_item(), Score.ok(2, "judge-b"))
    rec = iv.record()
    assert rec.config["bank_version"] == "synthetic-0"
    assert rec.config["judge_versions"] == ["judge-a", "judge-b"]
    assert len(rec.config["model"]["cuts"]) == 3 and rec.config["threshold"] == 0.8
    assert rec.stop_reason == "in_progress" and "instructions_in_answer" in rec.review_flags


def test_too_many_judge_failures_end_in_human_review(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1))
    while (item := iv.next_item()) is not None:
        iv.submit(item, Score.failed("timeout", V))
    rec = iv.record()
    assert rec.stop_reason == "judge_failures" and rec.decision.status == "incomplete"
    assert route(rec.decision, rec.review_flags) == "human_review"
