"""System boundaries as executable rules: which module may import which.

    schemas  <-  measurement  <-  decision  <-  engine  <-  simulate
       ^                                                       |
       +---------------- judges        cli (wires everything) -+
"""
import ast
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2] / "adaptive_interview"
ALLOWED = {
    "schemas": set(),
    "measurement": {"schemas"},
    "decision": {"measurement", "schemas"},
    "engine": {"decision", "measurement", "schemas"},  # never a judge or the simulator
    "judges": {"schemas"},
    "simulate": {"engine", "measurement", "schemas"},
    "cli": {"decision", "engine", "judges", "measurement", "schemas", "simulate"},
    "__main__": {"cli"},
    "__init__": set(),
}
CORE = ("schemas", "measurement", "decision", "engine")
NETWORK = {"urllib", "http", "socket", "requests", "httpx", "subprocess", "asyncio"}


def imports(module: str) -> tuple[set[str], set[str]]:
    """(internal modules, external top-level packages) imported by a module."""
    tree = ast.parse((PKG / f"{module}.py").read_text())
    internal, external = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level >= 1 and node.module:
                internal.add(node.module.split(".")[0])
            elif node.module and node.module.startswith("adaptive_interview."):
                internal.add(node.module.split(".")[1])
            elif node.module:
                external.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            external |= {alias.name.split(".")[0] for alias in node.names}
    return internal, external


def test_every_module_is_covered_by_the_rules():
    assert {p.stem for p in PKG.glob("*.py")} == set(ALLOWED)


@pytest.mark.parametrize("module", sorted(ALLOWED))
def test_a_module_only_imports_what_its_layer_allows(module):
    internal, _ = imports(module)
    assert internal <= ALLOWED[module], f"{module} imports {internal - ALLOWED[module]}"


def test_the_dependency_graph_has_no_cycles():
    try:
        order = list(TopologicalSorter({m: imports(m)[0] for m in ALLOWED}).static_order())
    except CycleError as exc:  # pragma: no cover - only on failure
        pytest.fail(f"import cycle: {exc}")
    assert order.index("schemas") < order.index("engine")


@pytest.mark.parametrize("module", CORE)
def test_the_core_does_no_network_or_process_io(module):
    _, external = imports(module)
    assert not external & NETWORK, f"{module} imports {external & NETWORK}"
