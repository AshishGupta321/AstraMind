"""Backward chaining: goal-directed proofs, Retrievable?, termination."""
import time

from conftest import percept

from logic import HornKB, WorldKB


def test_safe_query_returns_a_proof_tree():
    kb = HornKB()
    kb.tell_fact(("Visited", (2, 2)))
    kb.tell_fact(("NoTremor", (2, 2)))
    ok, proof = kb.backward_chain(("Safe", (2, 3)))
    assert ok
    assert proof[0] == "Safe([2,3])   [R2]"
    assert "  Visited([2,2])   [percept fact]" in proof
    assert "  NoTremor([2,2])   [percept fact]" in proof
    assert "  Adjacent([2,3],[2,2])   [built-in]" in proof


def test_unprovable_query_fails_cleanly():
    kb = HornKB()
    kb.tell_fact(("Visited", (2, 2)))
    kb.tell_fact(("Tremor", (2, 2)))
    assert kb.backward_chain(("Safe", (2, 3))) == (False, [])


def test_query_with_a_variable_finds_a_binding():
    kb = HornKB()
    kb.tell_fact(("Visited", (5, 5)))
    ok, proof = kb.backward_chain(("Safe", "?z"))
    assert ok and proof[0] == "Safe([5,5])   [R1]"


def test_retrievable_after_pickup():
    kb = WorldKB()
    kb.tell_percept(percept((1, 1), result="START"))
    kb.tell_percept(percept((1, 2), result="FOUND_FILE", has_file=True))
    ok, proof = kb.horn.backward_chain(("Retrievable",))
    assert ok
    assert proof[0] == "Retrievable()   [R13]"
    assert any("PickedUp([1,2])" in line for line in proof)
    assert any("Reachable([1,1])" in line for line in proof)


def test_retrievable_is_false_before_the_file_is_found():
    kb = WorldKB()
    kb.tell_percept(percept((1, 1), result="START"))
    assert kb.horn.backward_chain(("Retrievable",)) == (False, [])


def test_recursive_reachable_terminates_on_a_large_disconnected_region():
    """Rows 3-8 are all safe but cut off from MP: without loop checks and the
    failure memo, the loop-free path search here is exponential."""
    kb = HornKB()
    kb.tell_fact(("Reachable", (1, 1)), "background")
    for r in range(3, 9):
        for c in range(1, 9):
            kb.tell_fact(("Visited", (r, c)))
    t = time.time()
    ok, _ = kb.backward_chain(("Reachable", (8, 8)))
    assert not ok
    assert time.time() - t < 5
