"""Rebuilding an interview from its case record: what lets a service keep no state between answers."""
import json

import pytest

from adaptive_interview.engine import EngineConfig, Interview
from adaptive_interview.measurement import RatingScaleModel
from adaptive_interview.schemas import Bank, Claim, Item, Score

CLAIM = Claim("ml_evaluation", 2)
CONFUSION = ((0.9, 0.1, 0.0, 0.0), (0.05, 0.9, 0.05, 0.0), (0.0, 0.05, 0.9, 0.05), (0.0, 0.0, 0.1, 0.9))
CONFIGS = {
    "default": EngineConfig(),
    "high_risk_seed_3": EngineConfig(threshold=0.95, seed=3),
    "no_early_stop": EngineConfig(early_stop=False),
    "fixed_form": EngineConfig(fixed_levels=(1, 2, 1, 2, 3)),
    "noisy_judge": EngineConfig(judge_confusion=CONFUSION),
}


def score_for(i: int, item: Item) -> Score:
    """A scripted judge: strong on easy levels, weak on hard ones, one failure, one flag."""
    if i == 1:
        return Score.failed("timeout", "judge-v1")
    value = (3, 2, 1, 0)[item.level] if i % 3 else (2, 2, 2, 1)[item.level]
    return Score.ok(value, "judge-v1", rationale=f"turn {i}", key_points_met=("K1", "K2", "K3")[:value],
                    flags=("contradiction",) if i == 2 else ())


def drive(iv: Interview, start: int = 0, stop_after: int | None = None) -> Interview:
    i = start
    while (stop_after is None or i < stop_after) and (item := iv.next_item()) is not None:
        iv.submit(item, score_for(i, item), f"answer {i} to {item.id}")
        i += 1
    return iv


def as_json(record) -> dict:
    return json.loads(record.to_json())  # what a service would store and load back


@pytest.mark.parametrize("name", CONFIGS)
def test_a_finished_interview_rebuilds_identically_from_its_record(bank, name):
    original = drive(Interview(bank, CLAIM, config=CONFIGS[name])).record("cand-1")
    for stored in (original, as_json(original)):
        rebuilt = Interview.replay(bank, stored)
        assert rebuilt.done and rebuilt.next_item() is None
        assert rebuilt.record("cand-1").to_json() == original.to_json()


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("pending", [False, True], ids=["between_answers", "question_pending"])
def test_an_interrupted_interview_resumes_from_its_record_to_the_same_end(bank, k, pending):
    uninterrupted = drive(Interview(bank, CLAIM)).record("cand-1")
    part = drive(Interview(bank, CLAIM), stop_after=k)
    if pending:
        part.next_item()  # the question was sent, the process died before the answer came back
    stored = part.record("cand-1")
    assert stored.stop_reason == "in_progress" and len(stored.turns) == k
    resumed = drive(Interview.replay(bank, as_json(stored)), start=k)
    assert resumed.record("cand-1").to_json() == uninterrupted.to_json()


def test_a_record_from_another_bank_version_is_rejected(bank, real_bank):
    record = as_json(drive(Interview(bank, CLAIM)).record())
    with pytest.raises(ValueError, match="bank"):
        Interview.replay(real_bank, record)


def test_a_bank_that_changed_without_a_new_version_is_caught_at_the_first_different_question(bank):
    record = as_json(drive(Interview(bank, CLAIM)).record())
    first = record["turns"][0]["template_id"]
    edited = Bank(bank.version, bank.subdomain, bank.threshold, tuple(it for it in bank.items if it.template_id != first))
    with pytest.raises(ValueError, match="turn 1"):
        Interview.replay(edited, record)


def test_a_tampered_config_is_caught(bank):
    record = as_json(drive(Interview(bank, CLAIM)).record())
    record["config"]["seed"] = 1  # a different seed draws a different template
    with pytest.raises(ValueError, match="the engine asks"):
        Interview.replay(bank, record)


def test_a_different_measurement_model_is_rejected(bank):
    record = drive(Interview(bank, CLAIM)).record()
    with pytest.raises(ValueError, match="model"):
        Interview.replay(bank, record, model=RatingScaleModel(b=(-2.0, -1.0, 1.0, 2.0)))
    assert Interview.replay(bank, record, model=RatingScaleModel()).record().to_json() == record.to_json()


def test_a_record_whose_stop_reason_does_not_follow_from_its_turns_is_rejected(bank):
    record = as_json(drive(Interview(bank, CLAIM)).record())
    record["stop_reason"] = "bank_exhausted"
    with pytest.raises(ValueError, match="stopped with"):
        Interview.replay(bank, record)
