"""Unification with substitution, written from scratch in logic.py."""
from logic import fmt_atom, is_var, subst, unify


def test_variables_start_with_a_question_mark():
    assert is_var("?x") and not is_var("x") and not is_var((1, 2))


def test_variable_binds_to_a_cell_constant():
    assert unify(("Safe", "?x"), ("Safe", (3, 4)), {}) == {"?x": (3, 4)}


def test_identical_atoms_unify_with_no_bindings():
    assert unify(("Visited", (2, 1)), ("Visited", (2, 1)), {}) == {}


def test_different_constants_fail():
    assert unify(("Safe", (3, 4)), ("Safe", (3, 5)), {}) is None


def test_different_predicates_fail():
    assert unify(("Safe", "?x"), ("Mine", (3, 4)), {}) is None


def test_arity_mismatch_fails():
    assert unify(("Adjacent", "?x", "?y"), ("Adjacent", (1, 1)), {}) is None


def test_shared_variable_must_bind_consistently():
    assert unify(("Adjacent", "?x", "?x"), ("Adjacent", (1, 1), (1, 1)), {}) == {"?x": (1, 1)}
    assert unify(("Adjacent", "?x", "?x"), ("Adjacent", (1, 1), (1, 2)), {}) is None


def test_existing_bindings_are_respected():
    assert unify(("Safe", "?x"), ("Safe", (2, 2)), {"?x": (2, 2)}) == {"?x": (2, 2)}
    assert unify(("Safe", "?x"), ("Safe", (2, 3)), {"?x": (2, 2)}) is None


def test_variable_to_variable_chains_resolve_through_subst():
    theta = unify(("P", "?x", "?y"), ("P", "?y", (4, 4)), {})
    assert subst(theta, "?x") == (4, 4) and subst(theta, "?y") == (4, 4)


def test_occurs_check_prevents_infinite_terms():
    assert unify("?x", ("f", "?x"), {}) is None


def test_failure_propagates():
    assert unify(("Safe", "?x"), ("Safe", (1, 1)), None) is None


def test_subst_and_formatting():
    atom = subst({"?x": (3, 4), "?y": (2, 4)}, ("Adjacent", "?x", "?y"))
    assert atom == ("Adjacent", (3, 4), (2, 4))
    assert fmt_atom(atom) == "Adjacent([3,4],[2,4])"
