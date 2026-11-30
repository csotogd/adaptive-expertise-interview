"""Engine cost per answer: one posterior update plus choosing the next question (no judge, no I/O).

  python bench.py [--interviews 2000]

Also times rebuilding a finished interview from its case record, which a stateless service would do on every
answer. Real bank, random scores; the numbers are for this machine only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from adaptive_interview.engine import EngineConfig, Interview
from adaptive_interview.schemas import Bank, Claim, Score, load_bank

ROOT = Path(__file__).resolve().parent


def measure(bank: Bank, interviews: int = 2000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    turns, records = 0, []
    start = time.perf_counter()
    for k in range(interviews):
        iv = Interview(bank, Claim(bank.subdomain, int(rng.integers(1, 4))), config=EngineConfig(seed=k))
        while (item := iv.next_item()) is not None:
            iv.submit(item, Score.ok(int(rng.integers(0, 4)), "bench"))
            turns += 1
        records.append(json.loads(iv.record().to_json()))  # the decision and the person-fit check are included
    elapsed = time.perf_counter() - start
    start = time.perf_counter()
    for rec in records:
        Interview.replay(bank, rec)
    replayed = time.perf_counter() - start
    return {"interviews": interviews, "turns": turns, "ms_per_turn": 1000 * elapsed / turns,
            "ms_per_interview": 1000 * elapsed / interviews, "ms_replay_per_interview": 1000 * replayed / interviews}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--interviews", type=int, default=2000)
    r = measure(load_bank(ROOT / "data" / "bank_ml_eval.json"), ap.parse_args(argv).interviews)
    print(f"{r['interviews']:,.0f} interviews, {r['turns']:,.0f} answers (real bank, random scores)\n"
          f"  engine per answer:          {r['ms_per_turn']:.2f} ms  (update + next question, record amortised)\n"
          f"  engine per interview:       {r['ms_per_interview']:.2f} ms\n"
          f"  rebuild from case record:   {r['ms_replay_per_interview']:.2f} ms  (a stateless service pays at most this per answer)")


if __name__ == "__main__":
    main()
