"""Command line.

  python -m adaptive_interview demo --persona inflated_cv      # scripted demo (simulated answers), offline
  python -m adaptive_interview interview --answers FILE        # score real written answers with the LLM judge
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .decision import route
from .engine import EngineConfig, Interview, run_interview
from .judges import LLMJudge, ollama_transport
from .measurement import RatingScaleModel
from .schemas import LEVELS, TIERS, Claim, Response, load_bank
from .simulate import SimulatedCandidate, SimulatedJudge

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data" / "bank_ml_eval.json"


def _bar(p: float, width: int = 20) -> str:
    n = int(round(p * width))
    return "█" * n + "·" * (width - n)


def _print_turn(turn, item_prompt: str) -> None:
    s, post = turn.score, turn.posterior
    score = str(s.value) if s.status == "ok" else f"— ({s.status})"
    print(f"\nQ{turn.index} [{LEVELS[turn.level]}] {turn.template_id}: {item_prompt[:110]}{'…' if len(item_prompt) > 110 else ''}")
    print(f"   score {score}   theta ≈ {post.mean:+.2f} ± {post.sd:.2f}   90% CI [{post.ci90[0]:+.2f}, {post.ci90[1]:+.2f}]")
    for name, p in zip(TIERS[1:], post.p_above, strict=True):
        print(f"   P(above {name:12s}) {_bar(p)} {p:.2f}")


def _print_decision(rec) -> None:
    d = rec.decision
    tier = d.tier_name.replace("_", " ")
    status = "" if d.status == "not_yet_verified" else f" ({d.status})"
    print(f"Decision: {tier}{status} at confidence threshold {d.threshold:.2f} (the interview certifies at most advanced)")
    print(f"Claim check: {d.claim_check.replace('_', ' ')}   review flags: {', '.join(rec.review_flags) or 'none'}"
          f"   routing: {route(d, rec.review_flags).replace('_', ' ')}")


def demo(args: argparse.Namespace) -> None:
    personas = json.loads((ROOT / "data" / "personas.json").read_text())
    persona = personas[args.persona]
    bank, model = load_bank(BANK), RatingScaleModel()
    claim = Claim(**persona["claim"])
    prompts = {it.id: it.prompt for it in bank.items}

    def one(seed: int):
        cand_rng, judge_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
        cand = SimulatedCandidate(persona["hidden_theta"], model, cand_rng)
        judge = SimulatedJudge(judge_rng, flip=args.judge_noise)
        iv = Interview(bank, claim, model, EngineConfig(threshold=args.threshold, seed=seed))
        return run_interview(iv, cand.answer, judge, candidate_ref=f"persona:{args.persona}")

    rec = one(args.seed)
    print(f"Persona '{args.persona}': {persona['story']}")
    declared = TIERS[claim.declared_tier] if claim.declared_tier is not None else "none"
    print(f"Claim (from credentials, routes only): declared tier = {declared}")
    print("Answers are simulated from a hidden ability; the question text is the real bank.")
    for turn in rec.turns:
        _print_turn(turn, prompts[turn.item_id])
    print(f"\nStopped: {rec.stop_reason} after {len(rec.turns)} questions")
    _print_decision(rec)
    if args.runs:
        recs = [one(s) for s in range(args.runs)]
        tiers = Counter(r.decision.tier_name for r in recs)
        checks = Counter(r.decision.claim_check for r in recs)
        print(f"\nSame persona over {args.runs} seeds (the demo is not a cherry-picked seed):")
        print("   tiers:  " + ", ".join(f"{k} {v / args.runs:.0%}" for k, v in tiers.most_common()))
        print("   claim:  " + ", ".join(f"{k} {v / args.runs:.0%}" for k, v in checks.most_common()))
        print(f"   questions asked: mean {np.mean([len(r.turns) for r in recs]):.1f}")
    if args.json:
        Path(args.json).write_text(rec.to_json())
        print(f"\nCase record written to {args.json}")


def interview(args: argparse.Namespace) -> None:
    """Score scripted written answers (JSON: {item_id: answer}) through the engine with the LLM judge."""
    bank = load_bank(BANK)
    answers = json.loads(Path(args.answers).read_text())
    transport = None if args.replay else ollama_transport(args.model)
    judge = LLMJudge(transport, model_name=args.model, cache_dir=ROOT / "data" / "judge_cache")
    claim = Claim(bank.subdomain, args.claim)
    iv = Interview(bank, claim, config=EngineConfig(threshold=args.threshold))
    prompts = {it.id: it.prompt for it in bank.items}

    def answer(item):
        return Response(item.id, answers.get(item.id, "I don't know."))

    rec = run_interview(iv, answer, judge, candidate_ref=Path(args.answers).stem)
    for turn in rec.turns:
        _print_turn(turn, prompts[turn.item_id])
        print(f"   answer: {turn.response_text[:110]}{'…' if len(turn.response_text) > 110 else ''}")
        print(f"   judge:  {turn.score.rationale[:160]}")
    print(f"\nStopped: {rec.stop_reason} after {len(rec.turns)} questions")
    _print_decision(rec)
    if args.json:
        Path(args.json).write_text(rec.to_json())
        print(f"Case record written to {args.json}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="adaptive_interview")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="scripted demo with a simulated candidate (offline)")
    d.add_argument("--persona", default="inflated_cv", choices=["inflated_cv", "expert", "novice"])
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--runs", type=int, default=500, help="also show the outcome distribution over N seeds (0 = off)")
    d.add_argument("--threshold", type=float, default=None)
    d.add_argument("--judge-noise", type=float, default=0.1, help="probability the simulated judge is off by one")
    d.add_argument("--json", default=None, help="write the case record here")
    d.set_defaults(func=demo)
    i = sub.add_parser("interview", help="score written answers with the LLM judge (Ollama, or --replay from cache)")
    i.add_argument("--answers", required=True)
    i.add_argument("--claim", type=int, default=None)
    i.add_argument("--model", default="qwen2.5:7b")
    i.add_argument("--replay", action="store_true", help="use cached judge outputs only (no Ollama needed)")
    i.add_argument("--threshold", type=float, default=None)
    i.add_argument("--json", default=None, help="write the case record here")
    i.set_defaults(func=interview)
    args = ap.parse_args(argv)
    args.func(args)
