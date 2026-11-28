"""Percept encoding: each reading becomes the right CNF clauses and KB facts."""
from conftest import percept

import logic
from logic import WorldKB, percept_clauses, ring, sym


def clauses_of(out, prefix):
    return [frozenset(c) for label, cls in out if label.startswith(prefix) for c in cls]


def test_tremor_rule_is_a_biconditional_over_neighbours():
    out = percept_clauses((2, 2), True, "NONE")
    rule = clauses_of(out, "tremor rule")
    T = ("Tremor_2_2", False)
    nbs = [sym("Mine", n) for n in [(1, 2), (3, 2), (2, 1), (2, 3)]]
    # Tremor => some neighbour is a mine
    assert frozenset([T] + [(m, True) for m in nbs]) in rule
    # each neighbour mine => Tremor
    for m in nbs:
        assert frozenset([("Tremor_2_2", True), (m, False)]) in rule
    assert frozenset([("Tremor_2_2", True)]) in clauses_of(out, "percept")


def test_corner_cell_has_two_neighbours():
    rule = clauses_of(percept_clauses((1, 1), False, "NONE"), "tremor rule")
    assert len(rule) == 3          # 1 "some neighbour" clause + 2 converse clauses


def test_no_signal_clauses_while_carrying_the_file():
    out = percept_clauses((3, 3), False, None)
    assert not clauses_of(out, "signal rule")


def test_strong_rule_excludes_every_cell_outside_ring_1():
    rule = clauses_of(percept_clauses((4, 4), False, "STRONG"), "signal rule")
    for c in logic.ALL_CELLS:
        clause = frozenset([("Strong_4_4", False), (sym("File", c), False)])
        assert (clause in rule) == (c not in ring((4, 4), 1))


def test_none_signal_eliminates_everything_within_two():
    kb = WorldKB()
    kb.tell_percept(percept((3, 3)))
    cands = set(kb.file_candidates())
    near = set(ring((3, 3), 1) + ring((3, 3), 2)) | {(3, 3)}
    assert not (cands & near)
    assert len(cands) == 64 - len(near)


def test_start_percept_makes_no_claim_about_the_file_at_mp():
    kb = WorldKB()
    told = kb.tell_percept(percept((1, 1), result="START"))
    assert "¬File_1_1" not in told


def test_strong_signal_restricts_candidates_to_ring_1():
    kb = WorldKB()
    kb.tell_percept(percept((4, 4), signal="STRONG"))
    assert set(kb.file_candidates()) == set(ring((4, 4), 1))


def test_no_tremor_proves_all_neighbours_safe():
    kb = WorldKB()
    kb.tell_percept(percept((4, 4)))
    assert set(ring((4, 4), 1)) | {(4, 4)} <= kb.safe_cells()


def test_found_file_is_told_as_a_fact():
    kb = WorldKB()
    kb.tell_percept(percept((5, 5), result="FOUND_FILE", has_file=True))
    assert kb.prop.known((sym("File", (5, 5)), True))
    assert kb.file_candidates() == [(5, 5)]
