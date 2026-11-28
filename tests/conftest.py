"""Shared fixtures and helpers for the Operation Dead Drop test suite.

Run from the project root:   python -m pytest
"""
import json
import os
import random
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent  # noqa: E402
from sim import Sim  # noqa: E402

CELLS = [(r, c) for r in range(1, 9) for c in range(1, 9)]
INTEL_FILES = ("intel_live.csv", "sigint_pings.csv", "listening_posts.csv")


@pytest.fixture(scope="session", autouse=True)
def submitted_trace_is_never_touched():
    """Guard: the suite must not modify the submitted trace.log."""
    path = os.path.join(ROOT, "trace.log")

    def snapshot():
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return f.read()
    before = snapshot()
    yield
    assert snapshot() == before, "a test overwrote the submitted trace.log"


@pytest.fixture(autouse=True)
def trace_path(tmp_path, monkeypatch):
    """Every test writes its trace to a temp file, never the submitted trace.log."""
    path = str(tmp_path / "trace.log")
    monkeypatch.setattr(agent, "TRACE_FILE", path)
    return path


def percept(pos, tremor=False, signal="NONE", result="OK", has_file=False, alive=True):
    """A percept dict shaped exactly like sim.step() returns."""
    return {"pos": pos, "tremor": tremor, "signal": signal, "last_result": result,
            "agent_alive": alive, "has_file": has_file, "actions_left": 50,
            "mission_over": False}


def make_sim(tmp_path, file, mines, name="m", intel_from=None):
    """Build a Sim on a custom map. intel_from='map_A' copies that map's intel
    CSVs; None leaves the map without intel (agent must fall back to logic)."""
    map_dir = tmp_path / name
    map_dir.mkdir()
    with open(str(map_dir) + ".json", "w") as f:
        json.dump({"file": list(file), "mines": [list(m) for m in mines]}, f)
    if intel_from:
        for fn in INTEL_FILES:
            shutil.copy(os.path.join(ROOT, "maps", intel_from, fn), map_dir / fn)
    return Sim(str(map_dir) + ".json", str(map_dir), os.path.join(ROOT, "data"))


def random_map(rng):
    """A map that follows the briefing: 3-5 mines, MP and its neighbours clear."""
    free = [c for c in CELLS if c not in {(1, 1), (1, 2), (2, 1)}]
    mines = rng.sample(free, rng.randint(3, 5))
    file = rng.choice([c for c in CELLS if c not in mines and c != (1, 1)])
    return file, mines


@pytest.fixture
def rng():
    return random.Random(2026)


def truth(name):
    with open(os.path.join(ROOT, "maps", name + ".json")) as f:
        t = json.load(f)
    return tuple(t["file"]), {tuple(m) for m in t["mines"]}
