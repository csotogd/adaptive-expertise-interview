"""Shared fixtures. Tests are marked by folder: tests/unit -> @unit, tests/integration -> @integration, ...

Layers (fast to slow): unit, property, contract, architecture, integration, statistical (also @slow).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from adaptive_interview.schemas import Bank, Item, KeyPoint, load_bank

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
REAL_BANK = ROOT / "data" / "bank_ml_eval.json"
LAYERS = {"unit", "property", "integration", "contract", "architecture", "statistical"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        layer = Path(str(item.fspath)).resolve().relative_to(TESTS).parts[0]
        if layer in LAYERS:
            item.add_marker(getattr(pytest.mark, layer))
        if layer == "statistical":
            item.add_marker(pytest.mark.slow)


@pytest.fixture
def bank() -> Bank:
    """A synthetic bank: 8 templates x 4 levels (the engine never reads item text)."""
    kps = tuple(KeyPoint(f"k{i}", "point") for i in range(3))
    items = tuple(Item(f"t{t}.L{lv}", f"t{t}", "ml_evaluation", lv, "question", kps) for t in range(8) for lv in range(4))
    return Bank("synthetic-0", "ml_evaluation", 0.8, items)


@pytest.fixture(scope="session")
def real_bank() -> Bank:
    return load_bank(REAL_BANK)


@pytest.fixture
def fake_transport():
    """A stand-in for the LLM: returns a fixed reply (dict -> JSON) and records every prompt it received."""
    def make(reply):
        calls: list[str] = []

        def transport(system: str, user: str) -> str:
            calls.append(user)
            return reply if isinstance(reply, str) else json.dumps(reply)
        return transport, calls
    return make
