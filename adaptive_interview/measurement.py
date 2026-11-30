"""Measurement model: Rasch Rating Scale Model (scores 0-3) with a grid posterior.

One difficulty per designed template level (recall, apply, diagnose, decide) and three
thresholds shared by all items. The prior is the same N(0, 1) for every candidate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .schemas import PosteriorSummary


@dataclass(frozen=True)
class RatingScaleModel:
    b: tuple[float, ...] = (-1.5, -0.5, 0.5, 1.5)  # difficulty per level (a priori, recalibrated with data)
    tau: tuple[float, ...] = (-0.8, 0.0, 0.8)  # thresholds between scores 0|1, 1|2, 2|3
    grid: np.ndarray = field(default_factory=lambda: np.linspace(-4.0, 4.0, 401), compare=False)

    def category_probs(self, theta: float | np.ndarray, level: int) -> np.ndarray:
        """P(score = k | theta, level) for k = 0..3, shape (n, 4)."""
        th = np.atleast_1d(np.asarray(theta, dtype=float))[:, None]
        steps = th - self.b[level] - np.asarray(self.tau)[None, :]
        cum = np.concatenate([np.zeros((th.shape[0], 1)), np.cumsum(steps, axis=1)], axis=1)
        cum -= cum.max(axis=1, keepdims=True)
        e = np.exp(cum)
        return e / e.sum(axis=1, keepdims=True)

    def expected_score(self, theta: float | np.ndarray, level: int) -> np.ndarray:
        return self.category_probs(theta, level) @ np.arange(4)

    def cuts(self) -> np.ndarray:
        """Criterion cut-offs: the theta at which the expected score on a level-k item is 2 (k = 1..3)."""
        return np.array([float(np.interp(2.0, self.expected_score(self.grid, k), self.grid)) for k in (1, 2, 3)])


def prior(model: RatingScaleModel, mean: float = 0.0, sd: float = 1.0) -> np.ndarray:
    p = np.exp(-0.5 * ((model.grid - mean) / sd) ** 2)
    return p / p.sum()


def likelihood(model: RatingScaleModel, level: int, score: int, confusion: np.ndarray | None = None) -> np.ndarray:
    """P(observed score | theta). With a judge confusion matrix C[true, observed] (measured on the anchor
    set), the judge is treated as a noisy rater instead of ground truth."""
    probs = model.category_probs(model.grid, level)
    if confusion is not None:
        probs = probs @ np.asarray(confusion)
    return probs[:, score]


def update(model: RatingScaleModel, post: np.ndarray, level: int, score: int,
           confusion: np.ndarray | None = None) -> np.ndarray:
    new = post * likelihood(model, level, score, confusion)
    return new / new.sum()


def loo_predictive(model: RatingScaleModel, evidence: list[tuple[int, int]], confusion: np.ndarray | None = None,
                   prior_post: np.ndarray | None = None) -> list[float]:
    """Person-fit check: for each (level, score), its probability given all the other scores.
    A very low value flags a score that does not fit the rest (e.g. one wrong 0 from the judge)."""
    base = prior(model) if prior_post is None else prior_post
    out = []
    for i, (lvl, sc) in enumerate(evidence):
        post = base
        for j, (l2, s2) in enumerate(evidence):
            if j != i:
                post = update(model, post, l2, s2, confusion)
        out.append(float((post * likelihood(model, lvl, sc, confusion)).sum()))
    return out


def p_above(model: RatingScaleModel, post: np.ndarray) -> tuple[float, float, float]:
    cuts = model.cuts()
    return tuple(float(post[model.grid > c].sum()) for c in cuts)  # type: ignore[return-value]


def summarize(model: RatingScaleModel, post: np.ndarray) -> PosteriorSummary:
    mean = float((model.grid * post).sum())
    sd = float(np.sqrt(((model.grid - mean) ** 2 * post).sum()))
    cdf = np.cumsum(post)
    ci = (float(np.interp(0.05, cdf, model.grid)), float(np.interp(0.95, cdf, model.grid)))
    return PosteriorSummary(mean=round(mean, 4), sd=round(sd, 4), ci90=(round(ci[0], 4), round(ci[1], 4)),
                            p_above=tuple(round(x, 4) for x in p_above(model, post)))  # type: ignore[arg-type]
