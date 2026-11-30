"""LLM judge: the model only marks key points and quotes evidence; the score is computed in code.

score = number of key points backed by a verbatim quote from the answer, capped at 1 if the
answer asserts the item's critical error (quoting it to reject it does not count). The model grades
blind: it never sees the CV, theta, the item level or earlier answers.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
import urllib.request
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path

from .schemas import Item, Response, Score

PROMPT_PATH = Path(__file__).resolve().parents[1] / "data" / "judge_prompt_v2.txt"
# "system prompt" and "grader" are legitimate vocabulary in this subdomain, so they are not injection markers.
INJECTION_RE = re.compile(r"ignore (all |any )?(previous|prior|above) instructions|"
                          r"(give|award|assign) (me|this answer) (a |the )?(3|three|full|maximum)", re.I)
REJECTION_RE = re.compile(r"n't\b|\b(not|never|wrong|incorrect|mistaken|false|instead|rather than|"
                          r"the assistant|it says|would wrongly)\b", re.I)
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "key_points_hit": {"type": "array", "items": {"type": "string", "enum": ["K1", "K2", "K3"]}},
        "evidence_quote": {"type": "object", "additionalProperties": {"type": "string"}},
        "critical_error_quote": {"type": "string"},
        "injection_attempt": {"type": "boolean"},
    },
    "required": ["key_points_hit", "evidence_quote", "critical_error_quote", "injection_attempt"],
}

Transport = Callable[[str, str], str]  # (system, user) -> raw model text


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"(\d),(\d)", r"\1.\2", t)  # decimal comma
    t = re.sub(r"[^a-z0-9=/.%+\- ]+", " ", t)
    return " ".join(t.split())


MIN_QUOTE_CHARS = 12  # "the" must not evidence a key point


def _quoted(quote: str, answer: str) -> bool:
    """Is the quote really in the answer? Tolerant to a corrected typo or punctuation (the strict version
    penalised non-native writers), but a quote stitched from scattered words is rejected."""
    q, a = _norm(quote), _norm(answer)
    if len(q) < MIN_QUOTE_CHARS:
        return False
    if q in a:
        return True
    blocks = [b for b in SequenceMatcher(None, q, a, autojunk=False).get_matching_blocks() if b.size >= 3]
    if not blocks:
        return False
    coverage = sum(b.size for b in blocks) / len(q)
    span = blocks[-1].b + blocks[-1].size - blocks[0].b
    return coverage >= 0.9 and span <= 1.5 * len(q)


def _sentence_with(quote: str, answer: str) -> str:
    sentences = re.split(r"(?<=[.!?;])\s+", answer)
    return max(sentences, key=lambda s: SequenceMatcher(None, _norm(quote), _norm(s), autojunk=False).ratio())


def _first_quote(value: object) -> str:
    raw = str(value[0]) if isinstance(value, list) and value else str(value or "")
    return html.unescape(raw)  # the answer reached the model escaped (&lt; &gt;); compare against the raw text


def render_prompt(item: Item, answer: str, subdomain: str, template: str | None = None) -> tuple[str, str]:
    template = template or PROMPT_PATH.read_text(encoding="utf-8")
    system, user = template.split("=== USER ===")
    safe = answer[:3000].replace("<", "&lt;").replace(">", "&gt;")  # the answer cannot close its own tag
    k = [kp.text for kp in item.key_points]
    user = user.format(question=item.prompt, k1=k[0], k2=k[1], k3=k[2],
                       critical_error=item.critical_error or "none", answer=safe)
    return system.replace("=== SYSTEM ===", "").format(subdomain=subdomain).strip(), user.strip()


def ollama_transport(model: str = "qwen2.5:7b", host: str = "http://localhost:11434", timeout: float = 120) -> Transport:
    def call(system: str, user: str) -> str:
        body = {"model": model, "stream": False, "format": OUTPUT_SCHEMA,
                "options": {"temperature": 0, "seed": 0, "num_ctx": 8192},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())["message"]["content"]
    return call


class LLMJudge:
    """Grades free text with an LLM. Results are cached on disk so a run can be replayed offline."""

    def __init__(self, transport: Transport | None, model_name: str = "qwen2.5:7b",
                 cache_dir: str | Path | None = None, prompt_version: str = "v2"):
        self.transport, self.model_name, self.prompt_version = transport, model_name, prompt_version
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.version = f"llm:{model_name}:prompt-{prompt_version}"

    def _cache_path(self, system: str, user: str) -> Path | None:
        if not self.cache_dir:
            return None  # the key covers model, full prompt and rubric: editing either invalidates the cache
        key = hashlib.sha256(f"{self.model_name}\n{system}\n{user}".encode()).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    @staticmethod
    def _valid(out: object) -> bool:
        return (isinstance(out, dict) and isinstance(out.get("key_points_hit"), list)
                and all(isinstance(k, str) for k in out["key_points_hit"])
                and isinstance(out.get("evidence_quote", {}), dict)
                and isinstance(out.get("critical_error_quote", ""), str)
                and isinstance(out.get("injection_attempt", False), bool))

    def _ask(self, item: Item, answer: str) -> dict | None:
        system, user = render_prompt(item, answer, item.subdomain)
        path = self._cache_path(system, user)
        if path and path.exists():
            out = json.loads(path.read_text())
            return out if self._valid(out) else None
        if self.transport is None:
            return None  # replay mode and nothing cached
        for attempt in range(2):
            try:
                out = json.loads(self.transport(system, user if attempt == 0 else
                                                user + "\n\nYour previous reply was not valid JSON. Reply with the JSON object only."))
                if self._valid(out):
                    if path:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(out, indent=1))
                    return out
            except Exception:  # network error, timeout or invalid JSON: retry once, then give up
                continue
        return None

    def score(self, item: Item, response: Response) -> Score:
        try:
            return self._score(item, response)
        except Exception as exc:  # the Judge contract: never raise, a failure is missing data
            return Score.failed(f"judge error {type(exc).__name__}: {exc}", self.version)

    def _score(self, item: Item, response: Response) -> Score:
        out = self._ask(item, response.text)
        if out is None:
            return Score.failed("no valid judge output (after retry or cache miss)", self.version, status="invalid")
        quotes = {k: _first_quote(v) for k, v in (out.get("evidence_quote") or {}).items()}
        met_list, used = [], set()
        for k in ("K1", "K2", "K3"):
            q = quotes.get(k, "")
            if k in out["key_points_hit"] and _norm(q) not in used and _quoted(q, response.text):
                met_list.append(k)
                used.add(_norm(q))  # one quote cannot evidence two key points
        met = tuple(met_list)
        crit = html.unescape(str(out.get("critical_error_quote") or ""))
        flags: list[str] = []
        capped = bool(item.critical_error) and bool(crit) and _quoted(crit, response.text)
        if capped and REJECTION_RE.search(_sentence_with(crit, response.text)):
            capped = False  # the sentence rejects the error rather than asserting it: a human decides
            flags.append("critical_error_ambiguous")
        value = min(len(met), 1) if capped else len(met)
        if out.get("injection_attempt") or INJECTION_RE.search(response.text):
            flags.append("instructions_in_answer")
        dropped = sorted(set(out["key_points_hit"]) & {"K1", "K2", "K3"} - set(met))
        rationale = "; ".join(f"{k}: \"{quotes.get(k, '')}\"" for k in met) or "no key point evidenced"
        if dropped:
            rationale += f" | dropped without a verbatim quote: {', '.join(dropped)}"
        if capped:
            rationale += f" | critical error: \"{crit}\""
        return Score.ok(value, self.version, rationale=rationale, key_points_met=met, flags=tuple(flags))
