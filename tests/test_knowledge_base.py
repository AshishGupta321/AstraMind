"""PropKB storage, TELL, unit closure and the background rules."""
from conftest import percept

from logic import ALL_CELLS, MAX_MINES, PropKB, WorldKB, sym


def test_tell_derives_units_by_unit_resolution():
    kb = PropKB()
    kb.tell([[("A", True), ("B", True)]])
    assert kb.value(("B", True)) is None
    kb.tell([[("A", False)]])
    assert kb.known(("B", True))
    val, cid, ante = kb.units["B"]
    assert val is True and ante == ["A"]


def test_duplicate_and_tautological_clauses_are_ignored():
    kb = PropKB()
    kb.tell([[("A", True), ("B", True)], [("B", True), ("A", True)], [("C", True), ("C", False)]])
    assert len(kb.clauses) == 1


def test_contradiction_is_detected():
    kb = PropKB()
    kb.tell([[("A", True)]])
    kb.tell([[("A", False)]])
    assert kb.contradiction is not None


def test_mp_and_its_neighbours_are_safe_from_the_start():
    assert {(1, 1), (1, 2), (2, 1)} <= WorldKB().safe_cells()


def test_exactly_one_file():
    kb = WorldKB()
    kb.prop.tell([[(sym("File", (4, 5)), True)]])
    assert kb.file_candidates() == [(4, 5)]


def test_no_cell_holds_both():
    kb = WorldKB()
    kb.prop.tell([[(sym("File", (6, 6)), True)]])
    assert (6, 6) in kb.safe_cells()


def test_at_most_five_mines_frees_every_other_cell():
    kb = WorldKB()
    mines = [(3, 3), (4, 6), (6, 2), (7, 7), (8, 4)]
    kb.prop.tell([[(sym("Mine", m), True)] for m in mines])
    kb._mine_cardinality()
    assert kb.mine_cells() == set(mines)
    assert kb.safe_cells() == set(ALL_CELLS) - set(mines)


def test_four_mines_do_not_trigger_the_cardinality_rule():
    kb = WorldKB()
    kb.prop.tell([[(sym("Mine", m), True)] for m in [(3, 3), (4, 6), (6, 2), (7, 7)]])
    kb._mine_cardinality()
    assert (5, 5) not in kb.safe_cells()
    assert MAX_MINES == 5


def test_tremor_with_three_safe_neighbours_pins_the_mine():
    kb = WorldKB()
    kb.tell_percept(percept((2, 1)))                    # no tremor: (3,1), (2,2) safe
    kb.tell_percept(percept((2, 2), tremor=True))       # mine in (3,2) or (2,3)
    kb.tell_percept(percept((1, 3)))                    # no tremor: (2,3) safe
    assert kb.mine_cells() == {(3, 2)}
