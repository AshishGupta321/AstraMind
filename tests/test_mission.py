"""End-to-end missions: practice maps and random maps under the briefing's rules."""
import time

import pytest
from conftest import make_sim, random_map

import agent
from sim import Sim


def run(sim):
    t = time.time()
    agent.run(sim)
    return sim.summary(), time.time() - t


@pytest.mark.parametrize("name,max_actions", [("map_A", 20), ("map_B", 40)])
def test_practice_maps_cleared_with_zero_risky_moves(name, max_actions, trace_path):
    s, secs = run(Sim.practice(name))
    assert s["file_extracted"] and s["agent_alive"]
    assert s["actions_used"] <= max_actions
    with open(trace_path, encoding="utf-8") as f:
        assert "RISK:" not in f.read()
    assert secs < 30


def test_map_a_is_solved_in_the_minimum_possible_actions():
    s, _ = run(Sim.practice("map_A"))
    assert s["actions_used"] == 15          # 7 out + 7 back + EXTRACT


def test_random_maps_deaths_only_on_flagged_risks(tmp_path, rng, trace_path):
    """40 random maps (logic only). The agent may die only on a move the trace
    marked as a calculated risk, and must stay inside the 30 s limit."""
    extracted = 0
    for i in range(40):
        file, mines = random_map(rng)
        sim = make_sim(tmp_path, file, mines, name="r%d" % i)
        s, secs = run(sim)
        assert secs < 30
        with open(trace_path, encoding="utf-8") as f:
            text = f.read()
        if not s["agent_alive"]:
            assert "RISK:" in text, "agent died without a flagged risk on map %s" % i
        extracted += s["file_extracted"]
    assert extracted >= 36                   # >= 90%; currently ~98% on random maps


def test_mission_stops_cleanly_when_nothing_is_reachable(tmp_path):
    # File boxed in by mines on every side: never provably reachable.
    sim = make_sim(tmp_path, file=(5, 5), mines=[(4, 5), (6, 5), (5, 4), (5, 6)])
    s, secs = run(sim)
    assert secs < 30
    assert s["actions_used"] <= 100
