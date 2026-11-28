"""Modules working together: intel -> agent -> trace.log."""
import re

import pytest
from conftest import make_sim

import agent
import intel
from sim import Sim


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def map_b_trace(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("b") / "trace.log")
    old, agent.TRACE_FILE = agent.TRACE_FILE, path
    try:
        sim = Sim.practice("map_B")
        agent.run(sim)
    finally:
        agent.TRACE_FILE = old
    return sim, read(path)


def test_intel_load_from_a_real_sim():
    b = intel.load(Sim.practice("map_A"))
    assert len(b.reports) == 14
    assert max(intel.CELLS, key=b.p_file) == (1, 8)


def test_trace_has_every_required_section(map_b_trace):
    _, text = map_b_trace
    assert text.startswith("OPERATION DEAD DROP - proof trace  map=map_B")
    for tag in ("PERCEPT", "TELL", "FC", "ASK", "DECIDE", "PROOF", "ACTION"):
        assert re.search(r"^%s\s" % tag, text, re.M), tag
    assert "PRE-MISSION BELIEF MAP" in text
    assert "SHOWCASE RESOLUTION PROOF: file pinned" in text
    assert "BACKWARD CHAINING: Retrievable?  -> True" in text
    assert "MISSION OVER (EXTRACTED)" in text


def test_golden_rule_every_move_is_proved_or_flagged(map_b_trace):
    """Every MOVE block carries a QED proof, or is explicitly marked as a calculated risk."""
    _, text = map_b_trace
    blocks = text.split("===== STEP ")[1:]
    moves = [b for b in blocks if "ACTION   ('MOVE'" in b]
    assert moves
    for b in moves:
        assert ("QED" in b and "[BC]" in b) or "UNPROVEN cell entered as a calculated risk" in b


def test_contradicted_intel_is_dropped_in_the_trace(map_b_trace):
    _, text = map_b_trace
    assert "DROP intel" in text


def test_agent_falls_back_to_logic_without_intel(tmp_path, trace_path):
    sim = make_sim(tmp_path, file=(1, 4), mines=[(5, 5), (6, 6), (7, 7)])   # no intel CSVs
    agent.run(sim)
    s = sim.summary()
    assert s["file_extracted"] and s["agent_alive"]
    assert "INTEL    unavailable" in read(trace_path)


def test_replay_recorder_sees_every_step_without_changing_the_mission():
    plain = Sim.practice("map_A")
    agent.run(plain)
    events = []
    recorded = Sim.practice("map_A")
    agent.run(recorded, recorder=events.append)
    assert recorded.summary() == plain.summary()
    steps = [e for e in events if e["type"] == "step"]
    assert len(steps) == plain.summary()["actions_used"] + 1       # + the final MISSION OVER block
    first = steps[0]
    assert {"percept", "proof", "action", "safe", "mines", "candidates", "visited", "p_file"} <= set(first)
    assert any(e["type"] == "note" and "BELIEF MAP" in e["title"] for e in events)


def test_demo_writes_a_self_contained_replay(tmp_path, monkeypatch):
    import demo
    monkeypatch.setattr(demo, "OUT", str(tmp_path / "replay.html"))
    monkeypatch.setattr(demo, "find_risk_map", lambda tmp: None)   # keep the test fast
    monkeypatch.setattr("sys.argv", ["demo.py", "--no-open"])
    demo.main()
    html = read(str(tmp_path / "replay.html"))
    assert "__MISSIONS__" not in html and '"title":"Map B"' in html
    assert "<script src" not in html and "http" not in html.split("<script", 1)[0]


def test_trace_file_is_utf8_and_written_where_configured(tmp_path, trace_path):
    sim = make_sim(tmp_path, file=(2, 2), mines=[(5, 5), (6, 6), (7, 7)])
    agent.run(sim)
    assert "¬Mine" in read(trace_path)
