"""Data contracts shared by every component.

The system boundaries live here: the engine only ever sees these types, so it cannot
tell a simulated judge from a keyword judge or an LLM judge.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

LEVELS = ("recall", "apply", "diagnose", "decide")
TIERS = ("not_yet_verified", "practitioner", "advanced", "expert")


@dataclass(frozen=True)
class KeyPoint:
    id: str
    text: str


@dataclass(frozen=True)
class Item:
    id: str
    template_id: str
    subdomain: str
    level: int  # index into LEVELS
    prompt: str
    key_points: tuple[KeyPoint, ...]
    family: str = "concept"  # "concept" | "find_the_error"
    critical_error: str = ""  # stating this caps the score at 1


@dataclass(frozen=True)
class Bank:
    version: str
    subdomain: str
    threshold: float  # default confidence threshold for this subdomain (0.8; 0.95 for high-risk)
    items: tuple[Item, ...]

    def templates(self) -> list[str]:
        return sorted({it.template_id for it in self.items})


@dataclass(frozen=True)
class Claim:
    """What the credentials say. Routes the interview; never enters the score."""
    subdomain: str
    declared_tier: int | None  # 1..3, or None if nothing was claimed
    source: str = "cv"  # "cv" | "linkedin" | "orcid" | "none"


@dataclass(frozen=True)
class Response:
    item_id: str
    text: str
    meta: Mapping[str, Any] = field(default_factory=dict)  # simulation only; the engine never reads it


@dataclass(frozen=True)
class Score:
    value: int | None
    status: Literal["ok", "failed", "invalid"]
    judge_version: str
    rationale: str = ""
    key_points_met: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()  # e.g. "contradiction", "instructions_in_answer": review lane only

    def __post_init__(self) -> None:
        ok = self.status == "ok"
        if ok != (self.value is not None) or (self.value is not None and not 0 <= self.value <= 3):
            raise ValueError(f"invalid Score: value={self.value!r} status={self.status!r}")

    @classmethod
    def ok(cls, value: int, judge_version: str, **kw: Any) -> Score:
        return cls(value=int(value), status="ok", judge_version=judge_version, **kw)

    @classmethod
    def failed(cls, reason: str, judge_version: str, status: Literal["failed", "invalid"] = "failed") -> Score:
        return cls(value=None, status=status, judge_version=judge_version, rationale=reason)


@dataclass(frozen=True)
class PosteriorSummary:
    mean: float
    sd: float
    ci90: tuple[float, float]
    p_above: tuple[float, float, float]  # P(theta > cut) for practitioner, advanced, expert


@dataclass(frozen=True)
class Turn:
    index: int
    item_id: str
    template_id: str
    level: int
    response_text: str
    score: Score
    posterior: PosteriorSummary


@dataclass(frozen=True)
class LevelDecision:
    tier: int
    tier_name: str
    status: Literal["provisional", "not_yet_verified", "incomplete"]
    determined: bool
    threshold: float
    p_above: tuple[float, float, float]
    claim_check: Literal["consistent", "below_claim", "above_claim", "inconclusive", "no_claim"]
    tier_gap: int | None


@dataclass(frozen=True)
class InterviewRecord:
    """The case file: everything needed to audit, appeal or re-score a decision."""
    record_version: str
    candidate_ref: str
    claim: Claim
    config: dict
    turns: tuple[Turn, ...]
    stop_reason: str
    decision: LevelDecision
    review_flags: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kw: Any) -> str:
        return json.dumps(self.to_dict(), indent=kw.pop("indent", 2), ensure_ascii=False, **kw)


class Judge(Protocol):
    version: str

    def score(self, item: Item, response: Response) -> Score:
        """Must not raise: failures come back as Score(status="failed" | "invalid")."""
        ...


def load_bank(path: str | Path) -> Bank:
    """Load and validate an item bank (one subdomain, templates x 4 levels, 3 key points each)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items: list[Item] = []
    seen: set[str] = set()
    for tpl in raw["templates"]:
        levels = sorted(it["level"] for it in tpl["items"])
        if levels != [0, 1, 2, 3]:
            raise ValueError(f"template {tpl['template_id']}: needs exactly levels 0..3, got {levels}")
        for it in tpl["items"]:
            kps = tuple(KeyPoint(k["id"], k["text"]) for k in it["key_points"])
            if len(kps) != 3:
                raise ValueError(f"{tpl['template_id']} level {it['level']}: needs 3 key points, got {len(kps)}")
            item_id = f"{tpl['template_id']}.L{it['level']}"
            if item_id in seen:
                raise ValueError(f"duplicate item id {item_id}")
            seen.add(item_id)
            items.append(Item(id=item_id, template_id=tpl["template_id"], subdomain=raw["subdomain"],
                              level=int(it["level"]), prompt=it["prompt"], key_points=kps,
                              family=tpl.get("family", "concept"), critical_error=it.get("critical_error", "")))
    return Bank(version=raw["bank_version"], subdomain=raw["subdomain"],
                threshold=float(raw.get("threshold", 0.8)), items=tuple(items))
