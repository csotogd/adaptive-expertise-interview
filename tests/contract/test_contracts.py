"""Formats other components (and stored case files) rely on. Changing them must be a deliberate, versioned decision."""
import json
from pathlib import Path

import pytest

from adaptive_interview.engine import Interview
from adaptive_interview.judges import OUTPUT_SCHEMA, LLMJudge
from adaptive_interview.schemas import Claim, Score

ROOT = Path(__file__).resolve().parents[2]
RECORD_KEYS = {"record_version", "candidate_ref", "claim", "config", "turns", "stop_reason", "decision", "review_flags"}
CLAIM_KEYS = {"subdomain", "declared_tier", "source"}
TURN_KEYS = {"index", "item_id", "template_id", "level", "response_text", "score", "posterior"}
SCORE_KEYS = {"value", "status", "judge_version", "rationale", "key_points_met", "flags"}
POSTERIOR_KEYS = {"mean", "sd", "ci90", "p_above"}
DECISION_KEYS = {"tier", "tier_name", "status", "determined", "threshold", "p_above", "claim_check", "tier_gap"}
CONFIG_KEYS = {"threshold", "bank_version", "judge_versions", "model", "min_items", "max_items", "max_failures", "seed"}


def check_record(rec: dict) -> None:
    assert set(rec) == RECORD_KEYS and rec["record_version"] == "1"
    assert set(rec["claim"]) == CLAIM_KEYS
    assert set(rec["decision"]) == DECISION_KEYS and len(rec["decision"]["p_above"]) == 3
    assert CONFIG_KEYS <= set(rec["config"])
    for turn in rec["turns"]:
        assert set(turn) == TURN_KEYS
        assert set(turn["score"]) == SCORE_KEYS
        assert set(turn["posterior"]) == POSTERIOR_KEYS and len(turn["posterior"]["ci90"]) == 2


def test_a_fresh_case_record_has_the_pinned_shape(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1))
    while (item := iv.next_item()) is not None:
        iv.submit(item, Score.ok(2, "j"), "answer")
    check_record(json.loads(iv.record().to_json()))


@pytest.mark.parametrize("path", sorted((ROOT / "results").glob("example_record_*.json")), ids=lambda p: p.name)
def test_committed_case_records_are_still_readable(path):
    """Old case files must stay readable: appeals and re-scoring work from them."""
    check_record(json.loads(path.read_text()))


def test_the_judge_output_schema_and_its_validator_agree():
    required = set(OUTPUT_SCHEMA["required"])
    assert required == {"key_points_hit", "evidence_quote", "critical_error_quote", "injection_attempt"}
    sample = {"key_points_hit": ["K1"], "evidence_quote": {"K1": "a quote"}, "critical_error_quote": "", "injection_attempt": False}
    assert set(sample) == required and LLMJudge._valid(sample)
    assert OUTPUT_SCHEMA["properties"]["key_points_hit"]["items"]["enum"] == ["K1", "K2", "K3"]


def test_the_committed_judge_cache_matches_the_output_contract():
    files = sorted((ROOT / "data" / "judge_cache").glob("*.json"))
    assert files, "the replayable cache should be committed"
    assert all(LLMJudge._valid(json.loads(f.read_text())) for f in files)
