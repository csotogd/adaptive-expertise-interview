"""Everything simulated lives here: candidates with a known theta, a noisy judge, populations, metrics.

Caveat: candidates are generated from the same model the engine assumes, so the metrics are an
upper bound. The miscalibration and noisy-judge scenarios only partly correct for that.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .engine import EngineConfig, Interview, run_interview
from .measurement import RatingScaleModel
from .schemas import Bank, Claim, Item, Judge, Response, Score


class SimulatedCandidate:
    """Answers with a score drawn from the RSM at their true theta (plus an optional template offset)."""

    def __init__(self, theta: float, model: RatingScaleModel, rng: np.random.Generator,
                 template_offsets: dict[str, float] | None = None):
        self.theta, self.model, self.rng = theta, model, rng
        self.offsets = template_offsets or {}

    def answer(self, item: Item) -> Response:
        b_true = self.model.b[item.level] + self.offsets.get(item.template_id, 0.0)
        shifted = RatingScaleModel(b=tuple(b if i != item.level else b_true for i, b in enumerate(self.model.b)),
                                   tau=self.model.tau, grid=self.model.grid)
        k = int(self.rng.choice(4, p=shifted.category_probs(self.theta, item.level)[0]))
        return Response(item_id=item.id, text="", meta={"true_score": k})


class SimulatedJudge:
    """Reads the true score and corrupts it: symmetric +-1 flips, systematic leniency (+1), failures."""

    def __init__(self, rng: np.random.Generator, flip: float = 0.0, lenient: float = 0.0, fail: float = 0.0):
        self.rng, self.flip, self.lenient, self.fail = rng, flip, lenient, fail
        self.version = f"sim:flip={flip},lenient={lenient},fail={fail}"

    def score(self, item: Item, response: Response) -> Score:
        if self.rng.random() < self.fail:
            return Score.failed("simulated judge failure", self.version)
        k = int(response.meta["true_score"])
        if self.rng.random() < self.flip:
            k += int(self.rng.choice([-1, 1]))
        if self.rng.random() < self.lenient:
            k += 1
        return Score.ok(min(max(k, 0), 3), self.version)


class _FailAsZero:
    """Ablation only: the naive policy that turns a judge failure into a score of 0."""

    def __init__(self, judge: Judge):
        self.judge, self.version = judge, judge.version + ",fail_as_zero"

    def score(self, item: Item, response: Response) -> Score:
        s = self.judge.score(item, response)
        return s if s.status == "ok" else Score.ok(0, self.version)


def judge_confusion(flip: float = 0.0, lenient: float = 0.0) -> tuple[tuple[float, ...], ...]:
    """C[true, observed] for SimulatedJudge (exact for flip-only or lenient-only judges; in production the matrix
    is estimated on a human-scored anchor set, here it is the true one: an oracle, so N8 is a best case)."""
    c = np.zeros((4, 4))
    for k in range(4):
        for dk, pf in ((-1, flip / 2), (0, 1 - flip), (1, flip / 2)):
            k1 = min(max(k + dk, 0), 3)
            c[k, k1] += pf * (1 - lenient)
            c[k, min(k1 + 1, 3)] += pf * lenient
    return tuple(tuple(float(x) for x in row) for row in c)


def population(name: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if name == "normal":
        return rng.normal(0.0, 1.0, n)
    if name == "bimodal":  # applicants who are either clearly novices or clearly practitioners+
        return np.where(rng.random(n) < 0.5, rng.normal(-0.8, 0.5, n), rng.normal(1.5, 0.5, n))
    raise ValueError(f"unknown population {name!r}")


@dataclass(frozen=True)
class Scenario:
    name: str
    population: str = "normal"
    flip: float = 0.0
    lenient: float = 0.0
    fail: float = 0.0
    miscalibration_sd: float = 0.0  # sd of true template difficulty offsets vs. the bank's priors
    config: EngineConfig = EngineConfig()
    claim_tier: int | None = None
    fail_as_zero: bool = False  # ablation: score judge failures as 0 instead of missing data


def run_scenario(bank: Bank, sc: Scenario, n: int = 1000, seed: int = 0,
                 model: RatingScaleModel | None = None) -> dict:
    """Simulate n interviews. Each candidate gets its own RNG streams so scenarios share candidates."""
    model = model or RatingScaleModel()
    root = np.random.SeedSequence(seed)
    pop_rng, bank_rng = (np.random.default_rng(s) for s in root.spawn(2))
    thetas = population(sc.population, n, pop_rng)
    offsets = {t: float(o) for t, o in zip(bank.templates(), bank_rng.normal(0, sc.miscalibration_sd, len(bank.templates())), strict=True)}
    cuts = model.cuts()
    rows = []
    for theta, child in zip(thetas, np.random.SeedSequence([seed, 1]).spawn(n), strict=True):
        cand_ss, judge_ss, eng_ss = child.spawn(3)
        cand = SimulatedCandidate(theta, model, np.random.default_rng(cand_ss), offsets)
        sim_judge = SimulatedJudge(np.random.default_rng(judge_ss), sc.flip, sc.lenient, sc.fail)
        judge: Judge = _FailAsZero(sim_judge) if sc.fail_as_zero else sim_judge
        cfg = replace(sc.config, seed=int(eng_ss.generate_state(1)[0]))
        rec = run_interview(Interview(bank, Claim(bank.subdomain, sc.claim_tier), model, cfg), cand.answer, judge)
        last = rec.turns[-1].posterior if rec.turns else None
        rows.append({"theta": float(theta), "true_tier": min(int((theta > cuts).sum()), cfg.max_tier),
                     "true_tier_uncapped": int((theta > cuts).sum()), "tier": rec.decision.tier,
                     "aberrant": any(f.startswith("aberrant_score") for f in rec.review_flags),
                     "status": rec.decision.status, "determined": rec.decision.determined,
                     "n_asked": len(rec.turns), "mean": last.mean if last else 0.0,
                     "lo": last.ci90[0] if last else -9, "hi": last.ci90[1] if last else 9})
    return summarize_rows(rows) | {"scenario": sc.name, "n": n, "rows": rows}


def summarize_rows(rows: list[dict]) -> dict:
    th = np.array([r["theta"] for r in rows])
    est = np.array([r["mean"] for r in rows])
    tt = np.array([r["true_tier"] for r in rows])
    tier = np.array([r["tier"] for r in rows])
    cover = np.mean([(r["lo"] <= r["theta"] <= r["hi"]) for r in rows])
    return {"coverage90": float(cover), "rmse": float(np.sqrt(np.mean((est - th) ** 2))),
            "bias": float(np.mean(est - th)), "mean_items": float(np.mean([r["n_asked"] for r in rows])),
            "undetermined": float(np.mean([not r["determined"] for r in rows])),
            "exact_tier": float(np.mean(tier == tt)), "over_placed": float(np.mean(tier > tt)),
            "under_placed": float(np.mean(tier < tt)),
            "incomplete": float(np.mean([r["status"] == "incomplete" for r in rows])),
            "flagged_aberrant": float(np.mean([r["aberrant"] for r in rows])),
            "confusion": [[int(np.sum((tt == i) & (tier == j))) for j in range(3)] for i in range(3)]}
