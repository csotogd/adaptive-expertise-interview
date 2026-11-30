"""The committed case files rebuild from the bank alone: a crashed or scaled-out service loses nothing."""
import json
from pathlib import Path

import pytest

from adaptive_interview.engine import Interview

ROOT = Path(__file__).resolve().parents[2]
RECORDS = sorted((ROOT / "results").glob("example_record_*.json"))


@pytest.mark.parametrize("path", RECORDS, ids=lambda p: p.name)
def test_a_committed_case_record_rebuilds_the_same_interview(real_bank, path):
    stored = json.loads(path.read_text())
    got = json.loads(Interview.replay(real_bank, stored).record(stored["candidate_ref"]).to_json())
    assert [t["item_id"] for t in got["turns"]] == [t["item_id"] for t in stored["turns"]]
    assert [t["score"] for t in got["turns"]] == [t["score"] for t in stored["turns"]]
    assert (got["stop_reason"], got["review_flags"], got["config"]) == (stored["stop_reason"], stored["review_flags"], stored["config"])
    for key in ("tier", "tier_name", "status", "determined", "claim_check", "tier_gap"):
        assert got["decision"][key] == stored["decision"][key]
    assert got["decision"]["p_above"] == pytest.approx(stored["decision"]["p_above"], abs=1e-9)
    assert [t["posterior"]["mean"] for t in got["turns"]] == pytest.approx([t["posterior"]["mean"] for t in stored["turns"]], abs=1e-9)


def test_there_are_committed_records_to_rebuild():
    assert len(RECORDS) >= 2
