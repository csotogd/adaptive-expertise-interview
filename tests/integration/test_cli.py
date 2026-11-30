"""The command line, run in-process and as a module. Offline: the LLM judge replays from the committed cache."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from adaptive_interview.cli import main
from adaptive_interview.schemas import TIERS

ROOT = Path(__file__).resolve().parents[2]


def test_demo_prints_the_interview_and_writes_a_valid_case_record(tmp_path, capsys):
    out = tmp_path / "record.json"
    main(["demo", "--persona", "expert", "--runs", "0", "--json", str(out)])
    printed = capsys.readouterr().out
    assert "Decision:" in printed and "Claim check:" in printed
    rec = json.loads(out.read_text())
    assert rec["decision"]["tier_name"] in TIERS and rec["candidate_ref"] == "persona:expert"


def test_demo_distribution_over_seeds(capsys):
    main(["demo", "--persona", "novice", "--runs", "20"])
    assert "Same persona over 20 seeds" in capsys.readouterr().out


def test_interview_replay_reproduces_the_committed_case_record(tmp_path):
    """Regression: real written answers, real (cached) LLM judge outputs, same decision as the published record."""
    out = tmp_path / "record.json"
    main(["interview", "--answers", str(ROOT / "data" / "sample_answers.json"), "--claim", "1", "--replay", "--json", str(out)])
    got = json.loads(out.read_text())
    expected = json.loads((ROOT / "results" / "example_record_real_answers.json").read_text())
    for key in ("tier", "tier_name", "status", "claim_check", "tier_gap", "determined"):
        assert got["decision"][key] == expected["decision"][key]
    assert got["decision"]["p_above"] == pytest.approx(expected["decision"]["p_above"], abs=1e-3)
    assert [(t["item_id"], t["score"]["value"]) for t in got["turns"]] == [(t["item_id"], t["score"]["value"]) for t in expected["turns"]]


def test_the_package_runs_as_a_module():
    done = subprocess.run([sys.executable, "-m", "adaptive_interview", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and "demo" in done.stdout and "interview" in done.stdout


def test_an_unknown_persona_is_rejected():
    with pytest.raises(SystemExit) as exc:
        main(["demo", "--persona", "nobody"])
    assert exc.value.code == 2
