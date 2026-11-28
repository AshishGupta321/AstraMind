"""Forward chaining over the first-order Horn rules."""
from conftest import percept

from logic import HornKB, WorldKB, horn_rules, ring


def horn(*facts):
    kb = HornKB()
    for f in facts:
        kb.tell_fact(f)
    return kb


def derived(kb, pred):
    return {f[1] for f in kb.by_pred.get(pred, ())}


def test_rule_set_contains_the_briefing_examples():
    text = [str(r) for r in horn_rules()]
    assert "R2: Safe(?x) ⇐ Visited(?y) ∧ NoTremor(?y) ∧ Adjacent(?x,?y)" in text
    assert "R7: Eliminated(?x) ⇐ Visited(?y) ∧ NoSignal(?y) ∧ Within2(?x,?y)" in text


def test_no_tremor_derives_safe_neighbours():
    kb = horn(("Visited", (4, 4)), ("NoTremor", (4, 4)))
    kb.forward_chain()
    assert derived(kb, "Safe") == set(ring((4, 4), 1)) | {(4, 4)}


def test_no_signal_eliminates_cells_within_two():
    kb = horn(("Visited", (4, 4)), ("NoSignal", (4, 4)))
    kb.forward_chain()
    assert derived(kb, "Eliminated") == set(ring((4, 4), 1) + ring((4, 4), 2))


def test_tremor_with_one_unsafe_neighbour_derives_a_mine():
    kb = horn(("Visited", (1, 2)), ("Tremor", (1, 2)), ("Safe", (1, 1)), ("Safe", (2, 2)))
    kb.forward_chain()
    assert derived(kb, "Mine") == {(1, 3)}


def test_reachable_is_recursive_from_mp():
    kb = horn(("Reachable", (1, 1)), ("Safe", (1, 1)), ("Safe", (1, 2)),
              ("Safe", (1, 3)), ("Safe", (3, 3)))
    kb.forward_chain()
    assert derived(kb, "Reachable") == {(1, 1), (1, 2), (1, 3)}     # (3,3) is cut off


def test_two_readings_derive_file_location():
    kb = WorldKB()
    kb.tell_percept(percept((2, 2), signal="STRONG"))
    kb.tell_percept(percept((2, 4), signal="STRONG"))
    assert derived(kb.horn, "FileAt") == {(2, 3)}
    assert (2, 3) in derived(kb.horn, "Safe")                       # R3: no cell holds both


def test_forward_chaining_reaches_a_fixpoint():
    kb = horn(("Visited", (4, 4)), ("NoTremor", (4, 4)), ("NoSignal", (4, 4)))
    assert kb.forward_chain()
    assert kb.forward_chain() == []


def test_derived_facts_record_their_justification():
    kb = horn(("Visited", (4, 4)), ("NoTremor", (4, 4)))
    kb.forward_chain()
    rule, theta, support = kb.facts[("Safe", (5, 4))]
    assert rule == "R2" and ("NoTremor", (4, 4)) in support


def test_fol_and_propositional_kbs_agree_on_safe_cells():
    kb = WorldKB()
    for p in [percept((1, 1), result="START"), percept((1, 2)), percept((2, 2), tremor=True),
              percept((1, 3)), percept((2, 1))]:
        kb.tell_percept(p)
    assert derived(kb.horn, "Safe") <= kb.safe_cells()
    assert derived(kb.horn, "Mine") == kb.mine_cells()
