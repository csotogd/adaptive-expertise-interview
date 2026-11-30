"""Data contracts: invariants are enforced at construction and banks are validated on load."""
import dataclasses
import json

import pytest

from adaptive_interview.engine import Interview
from adaptive_interview.schemas import Claim, Score, load_bank


def test_a_valid_score_and_a_failure():
    assert Score.ok(3, "j").value == 3
    f = Score.failed("timeout", "j")
    assert f.value is None and f.status == "failed"
    assert Score.failed("bad json", "j", status="invalid").status == "invalid"


@pytest.mark.parametrize(("value", "status"), [(4, "ok"), (-1, "ok"), (None, "ok"), (2, "failed"), (0, "invalid")])
def test_score_rejects_impossible_combinations(value, status):
    with pytest.raises(ValueError):
        Score(value=value, status=status, judge_version="j")


def test_records_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Score.ok(2, "j").value = 3  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        Claim("ml_evaluation", 2).declared_tier = 3  # type: ignore[misc]


def _template(tid: str, levels=(0, 1, 2, 3), n_kp: int = 3) -> dict:
    return {"template_id": tid, "items": [
        {"level": lv, "prompt": f"{tid} q{lv}", "key_points": [{"id": f"K{k + 1}", "text": "x"} for k in range(n_kp)]}
        for lv in levels]}


def _write(tmp_path, templates, **extra) -> str:
    path = tmp_path / "bank.json"
    path.write_text(json.dumps({"bank_version": "t-1", "subdomain": "ml_evaluation", "templates": templates, **extra}))
    return str(path)


def test_load_bank_accepts_a_valid_bank_and_defaults_the_threshold(tmp_path):
    bank = load_bank(_write(tmp_path, [_template("T2"), _template("T1")]))
    assert (bank.version, bank.threshold, len(bank.items)) == ("t-1", 0.8, 8)
    assert bank.templates() == ["T1", "T2"]
    assert {it.id for it in bank.items} >= {"T1.L0", "T2.L3"}
    assert load_bank(_write(tmp_path, [_template("T1")], threshold=0.95)).threshold == 0.95


@pytest.mark.parametrize(("templates", "message"), [
    ([_template("T1", levels=(0, 1, 2))], "levels 0..3"),
    ([_template("T1", levels=(0, 1, 2, 2))], "levels 0..3"),
    ([_template("T1", n_kp=2)], "3 key points"),
    ([_template("T1"), _template("T1")], "duplicate"),
])
def test_load_bank_rejects_malformed_banks(tmp_path, templates, message):
    with pytest.raises(ValueError, match=message):
        load_bank(_write(tmp_path, templates))


def test_the_case_record_serialises_to_json_and_back(bank):
    iv = Interview(bank, Claim("ml_evaluation", 1))
    iv.submit(iv.next_item(), Score.ok(2, "j"), "an answer with ünïcode")
    rec = iv.record("candidate-1")
    loaded = json.loads(rec.to_json())
    assert loaded == json.loads(json.dumps(rec.to_dict()))
    assert loaded["turns"][0]["response_text"] == "an answer with ünïcode"  # ensure_ascii=False
    assert loaded["candidate_ref"] == "candidate-1" and loaded["record_version"] == "1"
