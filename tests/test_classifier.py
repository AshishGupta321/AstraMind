"""Intel ML: classifier, cost threshold, regression, clustering, beliefs."""
import os

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, truth

import intel

DATA = os.path.join(ROOT, "data")


@pytest.fixture(scope="module")
def trained():
    return intel.train_classifier(os.path.join(DATA, "intel_history.csv"))


def test_features_are_fixed_and_one_hot(trained):
    _, X, _ = trained
    assert list(X.columns) == ["claim_CLEAR", "claim_FILE", "claim_MINE", "source_DRONE",
                               "source_INFORMANT", "source_SATELLITE", "source_SIGINT",
                               "age_hrs", "corroborations", "signal"]
    assert (X.filter(like="claim_").sum(axis=1) == 1).all()
    assert (X.filter(like="source_").sum(axis=1) == 1).all()


def test_out_of_fold_auc_beats_0_8(trained):
    from sklearn.metrics import roc_auc_score
    _, X, y = trained
    assert roc_auc_score(y, intel.cv_probabilities(X, y)) > 0.8


def test_model_learned_sensible_directions(trained):
    model, X, _ = trained
    coef = dict(zip(X.columns, model[-1].coef_[0]))
    assert coef["corroborations"] > 0
    assert coef["age_hrs"] < 0
    assert coef["source_SATELLITE"] > coef["source_INFORMANT"]


def test_threshold_minimises_the_briefing_cost(trained):
    _, X, y = trained
    p = intel.cv_probabilities(X, y)
    costs = intel.threshold_costs(p, y)
    t = intel.choose_threshold(X, y)
    assert min(costs)[1] == t
    assert 0.5 <= t <= 0.7          # 50 FP vs 30 FN pushes it above 0.5
    cost_at = {c[1]: c[0] for c in costs}
    assert cost_at[t] < cost_at[0.5]


def test_regression_fits_the_calibration_data():
    reg, sigma = intel.fit_signal_regression(os.path.join(DATA, "ping_calibration.csv"))
    cal = pd.read_csv(os.path.join(DATA, "ping_calibration.csv"))
    assert reg.score(cal[["distance", "foliage"]].values, cal["strength_dbm"].values) > 0.95
    assert reg.coef_[0] < 0 and reg.coef_[1] < 0      # weaker with distance and foliage
    assert sigma < 1.0


def test_inverting_the_regression_recovers_distance():
    reg, _ = intel.fit_signal_regression(os.path.join(DATA, "ping_calibration.csv"))
    posts = pd.DataFrame({"foliage": [0.2, 0.8]})
    posts["strength_dbm"] = reg.predict(np.array([[3.0, 0.2], [6.0, 0.8]]))
    assert np.allclose(intel.post_distances(reg, posts), [3.0, 6.0])


@pytest.mark.parametrize("name", ["map_A", "map_B"])
def test_trilateration_finds_the_file(name):
    reg, sigma = intel.fit_signal_regression(os.path.join(DATA, "ping_calibration.csv"))
    posts = pd.read_csv(os.path.join(ROOT, "maps", name, "listening_posts.csv"))
    p = intel.trilaterate(reg, sigma, posts)
    assert abs(sum(p.values()) - 1) < 1e-9
    assert max(p, key=p.get) == truth(name)[0]


@pytest.mark.parametrize("name", ["map_A", "map_B"])
def test_biggest_ping_cluster_sits_on_the_file(name):
    clusters = intel.cluster_pings(os.path.join(ROOT, "maps", name, "sigint_pings.csv"))
    assert 2 <= len(clusters) <= 4
    r, c, n, _ = max(clusters, key=lambda k: k[2])
    f = truth(name)[0]
    assert abs(r - f[0]) <= 1 and abs(c - f[1]) <= 1
    assert sum(k[2] for k in clusters) == 42


def make_beliefs(reports):
    flat = {c: 1 / 64 for c in intel.CELLS}
    return intel.Beliefs(reports, 0.57, flat, flat)


def test_beliefs_drop_reports_that_sensors_contradict():
    reports = [{"id": "R1", "cell": (3, 3), "claim": "MINE", "q": 0.9, "trusted": True},
               {"id": "R2", "cell": (4, 4), "claim": "CLEAR", "q": 0.9, "trusted": True},
               {"id": "R3", "cell": (5, 5), "claim": "FILE", "q": 0.9, "trusted": True}]
    b = make_beliefs(reports)
    assert b.p_mine((3, 3)) > 0.5
    dropped = b.drop_contradicted(proven_safe={(3, 3)}, proven_mines={(4, 4)},
                                  file_candidates=[(6, 6)])
    assert {r["id"] for r in dropped} == {"R1", "R2", "R3"}
    assert b.p_mine((3, 3)) < 0.1


def test_untrusted_reports_do_not_move_beliefs():
    b0 = make_beliefs([])
    b = make_beliefs([{"id": "R1", "cell": (3, 3), "claim": "MINE", "q": 0.3, "trusted": False}])
    assert b.p_mine((3, 3)) == b0.p_mine((3, 3))


def test_mp_and_neighbours_have_zero_mine_belief():
    b = make_beliefs([])
    assert b.p_mine((1, 1)) == b.p_mine((1, 2)) == b.p_mine((2, 1)) == 0
