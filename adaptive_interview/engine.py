"""Adaptive interview engine: a small state machine that only consumes Scores.

It never imports a judge or the simulator; whoever drives it supplies Scores.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from .decision import decide
from .measurement import RatingScaleModel, loo_predictive, prior, summarize, update
from .schemas import Bank, Claim, InterviewRecord, Item, Judge, LevelDecision, Response, Score, Turn


@dataclass(frozen=True)
class EngineConfig:
    threshold: float | None = None  # None -> use the bank's threshold (0.8 default, 0.95 high-risk)
    min_items: int = 4  # scored items before an early stop is allowed
    max_items: int = 6  # scored items at most (one template each; ~25 min of written answers)
    max_failures: int = 2  # judge failures before the interview is marked incomplete
    seed: int = 0  # template choice within a level (light exposure control)
    fixed_levels: tuple[int, ...] | None = None  # baseline only: a non-adaptive fixed order of levels
    early_stop: bool = True  # stop as soon as the tier is clear (after min_items)
    max_tier: int = 2  # the interview certifies at most "advanced"
    misfit_alpha: float = 0.05  # flag a score whose leave-one-out probability is below this
    judge_confusion: tuple[tuple[float, ...], ...] | None = None  # C[true, observed] from the anchor set
    ablation_prior_shift: float = 0.0  # ablation only: 0 by design (the CV never moves the prior)


class Interview:
    def __init__(self, bank: Bank | Sequence[Item], claim: Claim, model: RatingScaleModel | None = None,
                 config: EngineConfig | None = None):
        self.model = model or RatingScaleModel()
        self.config = config or EngineConfig()
        items = bank.items if isinstance(bank, Bank) else tuple(bank)
        self.bank_version = bank.version if isinstance(bank, Bank) else "ad-hoc"
        default_thr = bank.threshold if isinstance(bank, Bank) else 0.8
        self.threshold = self.config.threshold if self.config.threshold is not None else default_thr
        self.claim = claim
        self._items: dict[str, dict[int, Item]] = {}
        for it in items:
            self._items.setdefault(it.template_id, {})[it.level] = it
        self._post = prior(self.model, mean=self.config.ablation_prior_shift)
        self._rng = np.random.default_rng(self.config.seed)
        self._used: set[str] = set()
        self._turns: list[Turn] = []
        self._n_scored = 0
        self._n_failed = 0
        self._pending: Item | None = None
        self._confusion = np.asarray(self.config.judge_confusion) if self.config.judge_confusion else None
        self.stop_reason: str | None = None

    @classmethod
    def replay(cls, bank: Bank | Sequence[Item], record: InterviewRecord | Mapping[str, Any],
               model: RatingScaleModel | None = None) -> Interview:
        """Rebuild an interview from its case record (an InterviewRecord or its JSON dict).

        A fresh engine is re-driven with the recorded claim, config and scores, so the random generator and every
        counter advance exactly as in the original run: the record is the only state a service needs to keep
        between answers. Raises ValueError if the bank, the model or the config is not the one the record was
        made with (the engine would ask different questions).
        """
        rec = record.to_dict() if isinstance(record, InterviewRecord) else record
        cfg = rec["config"]
        recorded = RatingScaleModel(b=tuple(cfg["model"]["b"]), tau=tuple(cfg["model"]["tau"]))
        model = model or recorded
        if (tuple(model.b), tuple(model.tau)) != (recorded.b, recorded.tau):
            raise ValueError("the measurement model differs from the one in the record")
        kw = {k: v for k, v in cfg.items() if k in {f.name for f in fields(EngineConfig)}}
        if kw.get("fixed_levels") is not None:
            kw["fixed_levels"] = tuple(kw["fixed_levels"])
        if kw.get("judge_confusion") is not None:
            kw["judge_confusion"] = tuple(tuple(row) for row in kw["judge_confusion"])
        iv = cls(bank, Claim(**rec["claim"]), model, EngineConfig(**kw))
        if iv.bank_version != cfg["bank_version"]:
            raise ValueError(f"the record was made with bank {cfg['bank_version']!r}, not {iv.bank_version!r}")
        for turn in rec["turns"]:
            item = iv.next_item()
            if item is None or item.id != turn["item_id"]:
                asked = item.id if item else None
                raise ValueError(f"turn {turn['index']}: the engine asks {asked!r} but the record has {turn['item_id']!r}")
            s = turn["score"]
            iv.submit(item, Score(**{**s, "key_points_met": tuple(s["key_points_met"]), "flags": tuple(s["flags"])}),
                      turn["response_text"])
        if rec["stop_reason"] != "in_progress" and (iv.next_item() is not None or iv.stop_reason != rec["stop_reason"]):
            raise ValueError(f"the record stopped with {rec['stop_reason']!r} but the engine does not")
        return iv

    # ---- state -----------------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.stop_reason is not None

    def posterior(self) -> np.ndarray:
        return self._post.copy()

    def _stop_check(self) -> str | None:
        cfg = self.config
        if self._n_failed >= cfg.max_failures:
            return "judge_failures"
        max_len = len(cfg.fixed_levels) if cfg.fixed_levels else cfg.max_items
        if self._n_scored >= max_len:
            return "max_items"
        if (cfg.early_stop and self._n_scored >= cfg.min_items
                and decide(self.model, self._post, self.threshold, max_tier=cfg.max_tier).determined):
            return "determined"
        return None

    def _target_level(self) -> int:
        if self.config.fixed_levels:
            return self.config.fixed_levels[self._n_scored]
        if self._n_scored == 0:  # the claim only chooses where to start
            declared = self.claim.declared_tier if self.claim.declared_tier is not None else 1
            return int(min(max(declared, 0), 3))
        theta_hat = summarize(self.model, self._post).mean
        return int(np.argmin([abs(b - theta_hat) for b in self.model.b]))

    def next_item(self) -> Item | None:
        """The next item to ask, or None when the interview is over (see stop_reason)."""
        if self._pending is not None:
            return self._pending
        if self.done:
            return None
        reason = self._stop_check()
        if reason:
            self.stop_reason = reason
            return None
        target = self._target_level()
        levels = sorted(range(4), key=lambda lv: (abs(self.model.b[lv] - self.model.b[target]), lv))
        for lv in levels:
            free = sorted(t for t, by_lv in self._items.items() if t not in self._used and lv in by_lv)
            if free:
                tpl = free[int(self._rng.integers(len(free)))]
                self._pending = self._items[tpl][lv]
                return self._pending
        self.stop_reason = "bank_exhausted"
        return None

    def submit(self, item: Item, score: Score, response_text: str = "") -> Turn:
        if item is not self._pending:
            raise ValueError("submit() must answer the item returned by next_item()")
        self._pending = None
        self._used.add(item.template_id)  # one template per interview: avoids local dependence
        if score.status == "ok":
            self._post = update(self.model, self._post, item.level, score.value, self._confusion)  # type: ignore[arg-type]
            self._n_scored += 1
        else:
            self._n_failed += 1  # missing data: the posterior is untouched, never scored as 0
        turn = Turn(index=len(self._turns) + 1, item_id=item.id, template_id=item.template_id, level=item.level,
                    response_text=response_text, score=score, posterior=summarize(self.model, self._post))
        self._turns.append(turn)
        return turn

    # ---- outputs ---------------------------------------------------------------------------
    def decision(self) -> LevelDecision:
        incomplete = self.stop_reason == "judge_failures" or self._n_scored < self.config.min_items
        return decide(self.model, self._post, self.threshold, self.claim, incomplete=incomplete, max_tier=self.config.max_tier)

    def aberrant_items(self) -> list[str]:
        """Scores that do not fit the rest of the interview: they go to human re-scoring before the tier is used."""
        scored = [t for t in self._turns if t.score.status == "ok"]
        if len(scored) < 3:
            return []
        p = loo_predictive(self.model, [(t.level, t.score.value) for t in scored if t.score.value is not None], self._confusion,
                           prior(self.model, mean=self.config.ablation_prior_shift))
        return [t.item_id for t, pi in zip(scored, p, strict=True) if pi < self.config.misfit_alpha]

    def record(self, candidate_ref: str = "anonymous") -> InterviewRecord:
        flags = tuple(sorted({f for t in self._turns for f in t.score.flags}
                             | {f"aberrant_score:{i}" for i in self.aberrant_items()}))
        judge_versions = sorted({t.score.judge_version for t in self._turns})
        cfg = {k: v for k, v in asdict(self.config).items() if k not in ("ablation_prior_shift", "judge_confusion") or v}
        cfg.update(threshold=self.threshold, bank_version=self.bank_version, judge_versions=judge_versions,
                   model={"b": list(self.model.b), "tau": list(self.model.tau),
                          "cuts": [round(float(c), 3) for c in self.model.cuts()]})
        return InterviewRecord(record_version="1", candidate_ref=candidate_ref, claim=self.claim, config=cfg,
                               turns=tuple(self._turns), stop_reason=self.stop_reason or "in_progress",
                               decision=self.decision(), review_flags=flags)


def run_interview(interview: Interview, answer: Callable[[Item], Response], judge: Judge,
                  candidate_ref: str = "anonymous") -> InterviewRecord:
    """The loop: next_item -> answer -> judge.score -> submit. A judge that raises counts as a failure."""
    while (item := interview.next_item()) is not None:
        response = answer(item)
        try:
            score = judge.score(item, response)
        except Exception as exc:  # judges should not raise; if one does, it is missing data, not a 0
            score = Score.failed(f"judge raised {type(exc).__name__}: {exc}", getattr(judge, "version", "unknown"))
        interview.submit(item, score, response.text)
    return interview.record(candidate_ref)
