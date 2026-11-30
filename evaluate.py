"""Simulation study: what each design choice buys. The single source of every number in the write-up.

  python evaluate.py            # -> results/metrics.json, results/table.md, results/numbers.md, results/fig_*.png
"""
from __future__ import annotations

import json
from pathlib import Path

from adaptive_interview.engine import EngineConfig
from adaptive_interview.schemas import load_bank
from adaptive_interview.simulate import Scenario, judge_confusion, run_scenario

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
N, SEED = 1000, 0


def main() -> None:
    OUT.mkdir(exist_ok=True)
    bank = load_bank(ROOT / "data" / "bank_ml_eval.json")
    design = Scenario("design: adaptive, threshold 0.80")
    res = {"design": run_scenario(bank, design, N, SEED)}
    L = round(res["design"]["mean_items"])
    scenarios = {
        "fixed_form": Scenario(f"fixed form, {L} items, no early stop",
                               config=EngineConfig(fixed_levels=tuple([1, 2] * 3)[:L], early_stop=False)),
        "fixed_order_stop": Scenario("fixed order + same stopping rule", config=EngineConfig(fixed_levels=(1, 2, 1, 2, 1, 2))),
        "threshold_95": Scenario("threshold 0.95 (high-risk dial)", config=EngineConfig(threshold=0.95)),
        "cv_as_prior": Scenario("ablation: CV used as prior (+1), same routing", config=EngineConfig(ablation_prior_shift=1.0)),
        "fail_missing": Scenario("judge fails 20%, treated as missing", fail=0.2),
        "fail_as_zero": Scenario("ablation: judge fails 20%, scored as 0", fail=0.2, fail_as_zero=True),
        "noisy_judge": Scenario("noisy judge (30% off by one)", flip=0.3),
        "lenient_judge": Scenario("lenient judge (+1 on 30%)", lenient=0.3),
        "lenient_modelled": Scenario("lenient judge, confusion modelled", lenient=0.3,
                                     config=EngineConfig(judge_confusion=judge_confusion(lenient=0.3))),
        "miscalibrated": Scenario("miscalibrated bank (sd 0.5 per template)", miscalibration_sd=0.5),
        "bimodal": Scenario("bimodal applicant population", population="bimodal"),
    }
    for key, sc in scenarios.items():
        res[key] = run_scenario(bank, sc, N, SEED)

    metrics = {k: {m: v for m, v in r.items() if m != "rows"} for k, r in res.items()}
    experts = [r for r in res["design"]["rows"] if r["true_tier_uncapped"] == 3]
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))

    cols = [("coverage90", "90% CI coverage"), ("mean_items", "questions"), ("exact_tier", "exact tier"),
            ("over_placed", "placed too high"), ("under_placed", "placed too low"), ("undetermined", "undetermined"),
            ("bias", "bias (logits)")]
    lines = ["| scenario | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m in metrics.values():
        vals = [f"{m[c]:.2f}" if c in ("mean_items", "bias") else f"{m[c]:.0%}" for c, _ in cols]
        lines.append(f"| {m['scenario']} | " + " | ".join(vals) + " |")
    conf = metrics["design"]["confusion"]
    cm = ["", "Design scenario, true tier (rows) x decided tier (columns); the interview certifies at most advanced:", "",
          "| true \\ decided | not yet verified | practitioner | advanced | recall |", "|---|---|---|---|---|"]
    for i, name in enumerate(("not yet verified", "practitioner", "advanced+")):
        row = conf[i]
        tot = max(sum(row), 1)
        cm.append(f"| {name} | " + " | ".join(str(x) for x in row) + f" | {row[i] / tot:.0%} |")
    (OUT / "table.md").write_text(f"Simulation: {N} candidates per scenario, seed {SEED}, bank {bank.version}, "
                                  "max 6 questions, min 4.\n\n" + "\n".join(lines) + "\n" + "\n".join(cm) + "\n")

    d, f = metrics["design"], metrics
    numbers = [
        ("N1", f"Adaptive interview: {d['mean_items']:.1f} questions on average (min 4, max 6)."),
        ("N2", f"90% intervals cover the true ability {d['coverage90']:.0%} of the time (sanity check: data come from the model)."),
        ("N3", f"Tier placement: {d['exact_tier']:.0%} exact, {d['over_placed']:.1%} too high, {d['under_placed']:.0%} too low."),
        ("N4", f"Undetermined at stop: {d['undetermined']:.0%} adaptive vs {f['fixed_form']['undetermined']:.0%} "
               f"for a fixed form of {L} items; a fixed order with the same stopping rule gets "
               f"{f['fixed_order_stop']['undetermined']:.0%} (so the gain comes mostly from stopping when the tier is clear)."),
        ("N5", f"Threshold dial: at 0.95, too high {f['threshold_95']['over_placed']:.1%} and too low "
               f"{f['threshold_95']['under_placed']:.0%} (vs {d['over_placed']:.1%} / {d['under_placed']:.0%} at 0.80)."),
        ("N6", f"CV as prior (ablation, same routing): placed too high rises from {d['over_placed']:.1%} to "
               f"{f['cv_as_prior']['over_placed']:.1%} (it also places fewer too low: {f['cv_as_prior']['under_placed']:.0%} "
               f"vs {d['under_placed']:.0%}; the cost lands on the clients)."),
        ("N7", f"With 20% judge failures: as missing data, bias {f['fail_missing']['bias']:+.2f} and coverage "
               f"{f['fail_missing']['coverage90']:.0%}; scored as 0, bias {f['fail_as_zero']['bias']:+.2f}, coverage "
               f"{f['fail_as_zero']['coverage90']:.0%}, too low {f['fail_as_zero']['under_placed']:.0%}."),
        ("N8", f"Lenient judge: placed too high rises from {d['over_placed']:.1%} to {f['lenient_judge']['over_placed']:.1%}; "
               f"modelling its confusion matrix brings it back to {f['lenient_modelled']['over_placed']:.1%} "
               "(best case: the true matrix; in production it is estimated on the anchor set)."),
        ("N9", f"Noisy judge: coverage {f['noisy_judge']['coverage90']:.0%}; miscalibrated bank: coverage "
               f"{f['miscalibrated']['coverage90']:.0%}, too high {f['miscalibrated']['over_placed']:.1%}."),
        ("N10", f"Bimodal applicants: {f['bimodal']['exact_tier']:.0%} exact tier, {f['bimodal']['undetermined']:.0%} undetermined."),
        ("N11", f"Person-fit check routes {d['flagged_aberrant']:.1%} of interviews to human re-scoring "
                "(a score that does not fit the others)."),
        ("N12", f"True experts reach the interview's ceiling (advanced) in "
                f"{sum(r['tier'] == 2 for r in experts) / max(len(experts), 1):.0%} of cases (n = {len(experts)}); "
                "expert is granted only after the trial period."),
    ]
    (OUT / "numbers.md").write_text("# Key numbers (generated by evaluate.py; cite these, never retype them)\n\n"
                                    + "\n".join(f"- **{k}** {v}" for k, v in numbers) + "\n")
    print((OUT / "table.md").read_text())
    print((OUT / "numbers.md").read_text())
    _figures(res)


def _figures(res: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping figures")
        return
    rows = res["design"]["rows"]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter([r["theta"] for r in rows], [r["mean"] for r in rows], s=6, alpha=0.4)
    ax.plot([-3, 3], [-3, 3], "k--", lw=1)
    ax.set(xlabel="true ability (simulated)", ylabel="posterior mean", xlim=(-3, 3.5), ylim=(-3, 3.5),
           title=f"Recovery: 90% CI coverage {res['design']['coverage90']:.0%}")
    fig.tight_layout()
    fig.savefig(OUT / "fig_recovery.png", dpi=150)
    plt.close(fig)

    keys = ["design", "fixed_form", "threshold_95", "cv_as_prior", "fail_as_zero", "lenient_judge", "lenient_modelled"]
    labels = ["design", "fixed form", "threshold .95", "CV as prior", "fail = 0", "lenient judge", "lenient, modelled"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = range(len(keys))
    series = [("over_placed", "placed too high", "#e4572e"), ("under_placed", "placed too low", "#4c78a8"),
              ("undetermined", "undetermined", "#999999")]
    for off, (m, lab, col) in zip((-0.27, 0, 0.27), series, strict=True):
        ax.bar([i + off for i in x], [res[k][m] for k in keys], width=0.27, label=lab, color=col)
    ax.set_xticks(list(x), labels, rotation=20, ha="right")
    ax.set_ylabel("share of candidates")
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(0, 0.8)
    ax.set_title("What each design choice buys", pad=28)
    fig.tight_layout()
    fig.savefig(OUT / "fig_design_choices.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
