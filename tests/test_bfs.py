"""BFS route planning through allowed (proven-safe) cells only."""
from agent import bfs, bfs_dist, move

ALL = {(r, c) for r in range(1, 9) for c in range(1, 9)}


def walk(start, path):
    cells = [start]
    for d in path:
        cells.append(move(cells[-1], d))
    return cells


def test_shortest_path_on_an_open_grid():
    path = bfs((1, 1), (3, 4), ALL)
    assert len(path) == 5
    assert walk((1, 1), path)[-1] == (3, 4)


def test_start_equals_goal():
    assert bfs((2, 2), (2, 2), ALL) == []


def test_never_leaves_the_allowed_cells():
    allowed = {(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3)}
    path = bfs((1, 1), (1, 3), allowed)
    assert path is not None
    assert set(walk((1, 1), path)) <= allowed
    assert len(path) == 6                         # (1,2) is not allowed: go round


def test_goal_outside_allowed_is_refused():
    assert bfs((1, 1), (5, 5), {(1, 1), (1, 2)}) is None


def test_unreachable_goal_returns_none():
    assert bfs((1, 1), (1, 3), {(1, 1), (1, 3)}) is None


def test_bfs_dist_matches_path_lengths():
    allowed = {(1, 1), (1, 2), (1, 3), (2, 3)}
    d = bfs_dist((1, 1), allowed)
    assert d == {(1, 1): 0, (1, 2): 1, (1, 3): 2, (2, 3): 3}
    for cell, n in d.items():
        assert len(bfs((1, 1), cell, allowed)) == n
