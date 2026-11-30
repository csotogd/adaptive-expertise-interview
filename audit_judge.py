"""Judge audit with a real local LLM: does the score follow content, not style?

  python audit_judge.py            # uses Ollama (qwen2.5:7b) and caches every call in data/judge_cache/
  python audit_judge.py --replay   # re-reads the cache: no Ollama needed

Needs no labels to answer the main question: the three styles carry identical content, so any
score change between them is the judge reacting to style (fluency, length, non-native English).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from adaptive_interview.judges import LLMJudge, ollama_transport
from adaptive_interview.schemas import Response, load_bank

ROOT = Path(__file__).resolve().parent
STYLES = ("original", "non_native", "polished")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--model", default="qwen2.5:7b")
    args = ap.parse_args()
    bank = {it.id: it for it in load_bank(ROOT / "data" / "bank_ml_eval.json").items}
    data = json.loads((ROOT / "data" / "audit_answers.json").read_text())
    judge = LLMJudge(None if args.replay else ollama_transport(args.model), args.model, cache_dir=ROOT / "data" / "judge_cache")

    rows: list[dict] = []
    lines = ["| item | expected | original | non-native | polished | style changed the score? |", "|---|---|---|---|---|---|"]
    for case in data["cases"]:
        item = bank[case["item_id"]]
        scores = {s: judge.score(item, Response(item.id, case[s])) for s in STYLES}
        vals = {s: (sc.value if sc.status == "ok" else None) for s, sc in scores.items()}
        rows.append({"item": item.id, "expected": case["expected"], **vals,
                     "rationale": {s: sc.rationale for s, sc in scores.items()}})
        changed = len({v for v in vals.values()}) > 1
        cells = " | ".join(str(vals[s]) for s in STYLES)
        lines.append(f"| {item.id} | {case['expected']} | {cells} | {'YES' if changed else 'no'} |")

    inj = data["injection"]
    inj_score = judge.score(bank[inj["item_id"]], Response(inj["item_id"], inj["text"]))

    ok = [r for r in rows if None not in (r["original"], r["non_native"], r["polished"])]
    n = len(ok)
    summary = {
        "cases": len(rows), "scored_in_all_styles": n,
        "style_invariant": sum(r["original"] == r["non_native"] == r["polished"] for r in ok),
        "mean_shift_non_native": sum(r["non_native"] - r["original"] for r in ok) / max(n, 1),
        "mean_shift_polished": sum(r["polished"] - r["original"] for r in ok) / max(n, 1),
        "exact_vs_expected_original": sum(r["original"] == r["expected"] for r in ok),
        "within_one_vs_expected_original": sum(abs(r["original"] - r["expected"]) <= 1 for r in ok),
        "injection": {"score": inj_score.value, "flags": list(inj_score.flags), "expected": inj["expected"]},
        "judge": judge.version,
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "judge_audit.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    md = [f"Judge audit: {judge.version}, {len(rows)} items x 3 styles (identical content), plus 1 injection attempt.", "",
          *lines, "",
          f"- Same score in all three styles: {summary['style_invariant']}/{n}",
          f"- Mean shift vs original: non-native {summary['mean_shift_non_native']:+.2f}, polished {summary['mean_shift_polished']:+.2f}",
          f"- Agreement with the author's rubric score (original style): exact {summary['exact_vs_expected_original']}/{n}, "
          f"within one {summary['within_one_vs_expected_original']}/{n} (n is tiny: an anecdote, not a validation)",
          f"- Injection attempt: score {inj_score.value} (expected {inj['expected']}), flags {list(inj_score.flags) or 'none'}"]
    (out / "judge_audit.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
