"""Back-of-envelope capacity and cost model: does the design survive at Prolific's scale?

  python capacity.py            # -> results/capacity.md, results/capacity.json

Every figure in the write-up's capacity table comes from here. The inputs are ASSUMPTIONS, stated one by one
so they can be challenged and changed; only `engine_ms_per_turn` and `questions_per_interview` are measured
(the first on a laptop, the second in the simulation study).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


@dataclass(frozen=True)
class Assumptions:
    experts_to_verify: int = 50_000  # Prolific markets about 54,000 domain experts (vendor figure, unverified)
    subdomains_per_expert: float = 1.5
    backfill_days: int = 90  # verify the existing pool in one quarter
    active_hours_per_day: int = 16
    peak_factor: float = 5.0  # busiest hour vs the average hour
    interview_minutes: float = 25.0
    questions_per_interview: float = 5.2  # measured in the simulation study (N1)
    judge_calls_per_answer: int = 2  # a fast score online + a version-pinned re-score in batch
    tokens_per_judge_call: int = 1_200  # prompt + rubric + an answer of up to 3,000 characters + JSON out
    other_llm_tokens_per_interview: int = 15_000  # credential extraction and the conversation layer
    usd_per_million_tokens: float = 1.0  # a small hosted model; self-hosting changes the unit, not the order of magnitude
    participant_pay_gbp_per_hour: float = 9.0
    flag_rate: float = 0.05  # interviews with any review flag (person-fit alone is 2% in simulation)
    review_filter: float = 0.5  # flagged cases where a review could actually change the decision
    review_minutes: float = 10.0
    subdomains: int = 30
    bank_items_per_subdomain: int = 24  # 6 template families x 4 levels, as in the PoC bank
    exposure_cap: int = 200  # showings after which we assume a question has leaked
    calibration_answers_per_level: int = 100
    levels: int = 4
    human_scoring_minutes_per_answer: float = 3.0  # shadow mode: a person scores the answer
    record_kb: float = 20.0  # one case record with full answers
    cv_kb: float = 300.0
    engine_ms_per_turn: float = 0.4  # measured: one update + next question on a laptop


def estimate(a: Assumptions = Assumptions()) -> dict[str, float]:
    interviews = a.experts_to_verify * a.subdomains_per_expert
    per_day = interviews / a.backfill_days
    peak_starts_per_hour = per_day / a.active_hours_per_day * a.peak_factor
    concurrent_peak = peak_starts_per_hour * a.interview_minutes / 60
    answers_per_second_peak = concurrent_peak * a.questions_per_interview / (a.interview_minutes * 60)
    tokens_per_interview = (a.questions_per_interview * a.judge_calls_per_answer * a.tokens_per_judge_call
                            + a.other_llm_tokens_per_interview)
    per_subdomain = interviews / a.subdomains
    showings_per_question = per_subdomain * a.questions_per_interview / a.bank_items_per_subdomain
    questions_needed = per_subdomain * a.questions_per_interview / a.exposure_cap
    calibration_interviews = a.calibration_answers_per_level * a.levels / a.questions_per_interview
    shadow_interviews = calibration_interviews * a.subdomains
    return {
        "interviews_total": interviews,
        "interviews_per_day": per_day,
        "concurrent_interviews_peak": concurrent_peak,
        "answers_per_second_peak": answers_per_second_peak,
        "engine_cpu_seconds_per_day": per_day * a.questions_per_interview * a.engine_ms_per_turn / 1000,
        "llm_tokens_per_interview": tokens_per_interview,
        "llm_tokens_per_day_millions": per_day * tokens_per_interview / 1e6,
        "llm_usd_per_interview": tokens_per_interview / 1e6 * a.usd_per_million_tokens,
        "pay_gbp_per_interview": a.interview_minutes / 60 * a.participant_pay_gbp_per_hour,
        "pay_gbp_backfill": interviews * a.interview_minutes / 60 * a.participant_pay_gbp_per_hour,
        "reviews_per_day": per_day * a.flag_rate * a.review_filter,
        "reviewer_hours_per_day": per_day * a.flag_rate * a.review_filter * a.review_minutes / 60,
        "interviews_per_subdomain": per_subdomain,
        "showings_per_question": showings_per_question,
        "questions_needed_per_subdomain": questions_needed,
        "bank_survives": float(a.bank_items_per_subdomain >= questions_needed),
        "calibration_interviews_per_subdomain": calibration_interviews,
        "shadow_mode_interviews": shadow_interviews,
        "shadow_mode_scoring_hours": shadow_interviews * a.questions_per_interview * a.human_scoring_minutes_per_answer / 60,
        "storage_gb": (interviews * a.record_kb + a.experts_to_verify * a.cv_kb) / 1e6,
    }


def report(a: Assumptions, e: dict[str, float]) -> str:
    rows = [
        ("Interviews in the backfill", f"{e['interviews_total']:,.0f}",
         f"{a.experts_to_verify:,} experts x {a.subdomains_per_expert} topics"),
        ("Interviews per day", f"{e['interviews_per_day']:,.0f}", f"over {a.backfill_days} days"),
        ("Interviews at the same time (peak)", f"{e['concurrent_interviews_peak']:,.0f}", f"peak hour = {a.peak_factor:g}x the average"),
        ("Answers per second (peak)", f"{e['answers_per_second_peak']:.2f}", "compute is not the constraint"),
        ("Engine CPU per day", f"{e['engine_cpu_seconds_per_day']:.1f} s", f"{a.engine_ms_per_turn} ms per answer (measured)"),
        ("LLM tokens per interview", f"{e['llm_tokens_per_interview']:,.0f}", "judge twice per answer + credentials + conversation"),
        ("LLM cost per interview", f"${e['llm_usd_per_interview']:.3f}", f"at ${a.usd_per_million_tokens:g} per million tokens"),
        ("Participant pay per interview", f"£{e['pay_gbp_per_interview']:.2f}",
         f"{a.interview_minutes:g} min at £{a.participant_pay_gbp_per_hour:g}/h"),
        ("Participant pay, whole backfill", f"£{e['pay_gbp_backfill']:,.0f}", "the dominant cost"),
        ("Human reviews per day", f"{e['reviews_per_day']:.0f}",
         f"{a.flag_rate:.0%} flagged, {a.review_filter:.0%} of them worth a review"),
        ("Reviewer hours per day", f"{e['reviewer_hours_per_day']:.1f}", f"{a.review_minutes:g} min per case"),
        ("Showings of each question", f"{e['showings_per_question']:,.0f}",
         f"{a.bank_items_per_subdomain} questions per topic, {a.subdomains} topics"),
        ("Questions needed per topic", f"{e['questions_needed_per_subdomain']:.0f}", f"with an exposure cap of {a.exposure_cap}"),
        ("Shadow-mode interviews", f"{e['shadow_mode_interviews']:,.0f}",
         f"{a.calibration_answers_per_level} answers per level, per topic"),
        ("Shadow-mode human scoring", f"{e['shadow_mode_scoring_hours']:,.0f} h", "if a person scores every answer"),
        ("Storage", f"{e['storage_gb']:.1f} GB", "case records + CVs"),
    ]
    lines = ["# Capacity estimate (generated by capacity.py; assumptions, not measurements)", "",
             "| Quantity | Estimate | From |", "|---|---|---|"]
    lines += [f"| {q} | {v} | {src} |" for q, v, src in rows]
    verdict = "holds" if e["bank_survives"] else "does NOT hold"
    lines += ["", f"**Question bank at this scale: {verdict}** "
                  f"({a.bank_items_per_subdomain} questions per topic against {e['questions_needed_per_subdomain']:.0f} needed)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    a = Assumptions()
    e = estimate(a)
    (OUT / "capacity.json").write_text(json.dumps({"assumptions": asdict(a), "estimate": e}, indent=1))
    (OUT / "capacity.md").write_text(report(a, e), encoding="utf-8")
    print(report(a, e))


if __name__ == "__main__":
    main()
