"""ASK by resolution refutation: proofs, completeness cases, and soundness on real maps."""
from conftest import make_sim, percept, random_map

import agent
from logic import PropKB, WorldKB, sym


def test_ask_returns_a_proof_ending_in_the_empty_clause():
    kb = PropKB()
    kb.tell([[("A", True), ("B", True)], [("A", False)]])
    ok, proof = kb.ask(("B", True))
    assert ok and "QED" in proof[-1]


def test_ask_refuses_what_is_not_entailed():
    kb = PropKB()
    kb.tell([[("A", True), ("B", True)]])
    assert kb.ask(("A", True)) == (False, [])
    assert kb.ask(("A", False)) == (False, [])


def test_set_of_support_needs_resolution_beyond_unit_closure():
    # (A ∨ B) ∧ (A ∨ ¬B) ⊨ A, but no unit clause exists to propagate.
    kb = PropKB()
    kb.tell([[("A", True), ("B", True)], [("A", True), ("B", False)]])
    assert kb.value(("A", True)) is None
    ok, proof = kb.ask(("A", True))
    assert ok and any("(empty clause)" in line for line in proof)


def test_two_strong_readings_pin_the_file_with_a_full_refutation():
    kb = WorldKB()
    kb.tell_percept(percept((2, 2), signal="STRONG"))   # file in {(1,2),(3,2),(2,1),(2,3)}
    kb.tell_percept(percept((2, 4), signal="STRONG"))   # file in {(1,4),(3,4),(2,3),(2,5)}
    assert kb.file_candidates() == [(2, 3)]
    ok, _ = kb.ask_file((2, 3))
    assert ok
    proof = kb.prop.pure_refutation((sym("File", (2, 3)), True))
    assert proof[0].startswith("goal File_2_3")
    assert any("(empty clause)" in line for line in proof)
    assert "QED" in proof[-1]


def test_pure_refutation_only_for_entailed_literals():
    kb = WorldKB()
    assert kb.prop.pure_refutation((sym("File", (5, 5)), True)) == []


def test_kb_is_sound_on_random_maps(tmp_path, rng):
    """Walk 25 random maps on proven-safe cells only; every derived fact must match the truth."""
    for i in range(25):
        file, mines = random_map(rng)
        sim = make_sim(tmp_path, file, mines, name="m%d" % i)
        kb, p, visited = WorldKB(), sim.reset(), set()
        while not p["mission_over"]:
            visited.add(p["pos"])
            kb.tell_percept(p)
            assert kb.prop.contradiction is None
            assert not (kb.safe_cells() & set(mines))
            assert kb.mine_cells() <= set(mines)
            assert p["has_file"] or file in kb.file_candidates()
            target, path, _, risky = agent.choose_target(p["pos"], visited, p["has_file"],
                                                         p["actions_left"], kb, None)
            if p["has_file"] and p["pos"] == (1, 1):
                p = sim.step(("EXTRACT",))
            elif not path or risky:
                break
            else:
                p = sim.step(("MOVE", path[0]))
        assert p["agent_alive"]
