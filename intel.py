"""
Intel and ML.

Runtime (called by agent.py):  load(sim) -> Beliefs
    - logistic-regression classifier on intel_history.csv -> P(accurate) for each
      intel_live report; reports above the cost-based threshold are trusted
    - linear regression strength ~ distance + foliage on ping_calibration.csv,
      inverted at the 5 listening posts -> distance to the file -> trilateration
    - k-means on sigint_pings.csv -> ping hotspots (one sits on the file)
    - belief map P(file), P(mine) per cell. Beliefs only order targets and rank
      calculated risks; they are never told to the KB as facts (sensors beat intel).
Offline:  python intel.py   -> metrics, confusion matrix, ROC/AUC (roc_curve.png),
                               threshold, regression and clustering results for ml_report.md
Models are fitted at load time (small data, well under a second) so no pickles ship.
"""
import math
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SIZE = 8
CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]

CLAIMS = ["CLEAR", "FILE", "MINE"]
SOURCES = ["DRONE", "INFORMANT", "SATELLITE", "SIGINT"]
NUMERIC = ["age_hrs", "corroborations", "signal"]

# Costs from the briefing's table, used to choose the trust threshold.
COST_FP = 50     # trusting a wrong report (e.g. a false CLEAR) can walk us onto a mine
COST_FN = 30     # ignoring a correct report (e.g. the true FILE) can cost the file
COST_STEP = 1

MINES_EXPECTED = 4.0   # briefing: 3 to 5 mines


# ---- classifier --------------------------------------------------------
def features(df):
    X = pd.DataFrame(index=df.index)
    for c in CLAIMS:
        X["claim_" + c] = (df["claim"] == c).astype(float)
    for s in SOURCES:
        X["source_" + s] = (df["source"] == s).astype(float)
    for n in NUMERIC:
        X[n] = df[n].astype(float)
    return X


def make_classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def train_classifier(history_csv):
    h = pd.read_csv(history_csv)
    X, y = features(h), h["accurate"].values
    model = make_classifier().fit(X, y)
    return model, X, y


def cv_probabilities(X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(make_classifier(), X, y, cv=cv, method="predict_proba")[:, 1]


def threshold_costs(p, y):
    """Total cost COST_FP*FP + COST_FN*FN for each candidate threshold."""
    out = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = p >= t
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        out.append((COST_FP * fp + COST_FN * fn, float(t), fp, fn))
    return out


def choose_threshold(X, y):
    """Threshold minimising cost on out-of-fold predictions."""
    return min(threshold_costs(cv_probabilities(X, y), y))[1]


# ---- regression --------------------------------------------------------
def fit_signal_regression(calibration_csv):
    """strength_dbm = b0 + bd*distance + bf*foliage. Returns (model, sigma_dist)
    where sigma_dist is the residual spread expressed in cells of distance."""
    cal = pd.read_csv(calibration_csv)
    X = cal[["distance", "foliage"]].values
    reg = LinearRegression().fit(X, cal["strength_dbm"].values)
    resid = cal["strength_dbm"].values - reg.predict(X)
    sigma = float(np.std(resid)) / abs(reg.coef_[0])
    return reg, sigma


def post_distances(reg, posts):
    """Invert the regression: distance = (strength - b0 - bf*foliage) / bd."""
    b0, (bd, bf) = reg.intercept_, reg.coef_
    return (posts["strength_dbm"] - b0 - bf * posts["foliage"]) / bd


def trilaterate(reg, sigma, posts):
    """P(file at cell) from listening posts (Gaussian error on Euclidean distance)."""
    est = post_distances(reg, posts).values
    rows, cols = posts["row"].values, posts["col"].values
    s = max(sigma, 0.5)            # cells are discrete: never trust below half a cell
    logp = {}
    for cell in CELLS:
        d = np.hypot(rows - cell[0], cols - cell[1])
        logp[cell] = float(-np.sum((est - d) ** 2) / (2 * s * s))
    return _normalise_log(logp)


# ---- clustering --------------------------------------------------------
def cluster_pings(pings_csv):
    """k-means on (row=y, col=x); k chosen by silhouette among 2..4.
    Returns list of (centre_row, centre_col, size, spread)."""
    p = pd.read_csv(pings_csv)
    pts = p[["y", "x"]].values
    best = None
    for k in (2, 3, 4):
        km = KMeans(k, n_init=10, random_state=0).fit(pts)
        s = silhouette_score(pts, km.labels_)
        if best is None or s > best[0]:
            best = (s, km)
    km = best[1]
    out = []
    for i, (r, c) in enumerate(km.cluster_centers_):
        members = pts[km.labels_ == i]
        spread = float(np.sqrt(np.mean(np.sum((members - [r, c]) ** 2, axis=1))))
        out.append((float(r), float(c), int(len(members)), spread))
    return out


def ping_prior(clusters):
    """Mixture of Gaussians around the hotspots, weighted by cluster size."""
    total = sum(c[2] for c in clusters)
    p = {}
    for cell in CELLS:
        v = 0.0
        for r, c, n, spread in clusters:
            s = max(spread, 0.7)
            v += (n / total) * math.exp(-((cell[0] - r) ** 2 + (cell[1] - c) ** 2) / (2 * s * s))
        p[cell] = v
    return _normalise(p)


# ---- beliefs -----------------------------------------------------------
def _normalise(p):
    z = sum(p.values())
    return {k: v / z for k, v in p.items()} if z > 0 else {k: 1.0 / len(p) for k in p}


def _normalise_log(logp):
    m = max(logp.values())
    return _normalise({k: math.exp(v - m) for k, v in logp.items()})


class Beliefs:
    """Per-cell priors plus the scored intel reports."""

    def __init__(self, reports, threshold, trilat, pingp):
        self.reports = reports          # list of dicts with q = P(accurate), trusted flag
        self.threshold = threshold
        self.trilat = trilat
        self.pingp = pingp
        self.dropped = []
        self._rebuild()

    def _rebuild(self):
        # File: regression (trilateration) x clustering, boosted by trusted FILE reports.
        pf = {c: self.trilat[c] * (0.2 + self.pingp[c] * len(CELLS)) for c in CELLS}
        pm = {c: MINES_EXPECTED / (len(CELLS) - 3) for c in CELLS}
        for r in self.reports:
            if not r["trusted"]:
                continue
            cell, q = r["cell"], r["q"]
            if r["claim"] == "FILE":
                pf[cell] *= 1 + 4 * q
            elif r["claim"] == "MINE":
                pm[cell] = 1 - (1 - pm[cell]) * (1 - q)
            elif r["claim"] == "CLEAR":
                pm[cell] *= (1 - q)
        for c in ((1, 1), (1, 2), (2, 1)):      # briefing: MP and its neighbours are clear
            pm[c] = 0.0
        self.pf = _normalise(pf)
        self.pm = pm

    def p_mine(self, cell):
        return self.pm[cell] * (1 - self.pf[cell])     # no cell holds both

    def p_file(self, cell):
        return self.pf[cell]

    def drop_contradicted(self, proven_safe, proven_mines, file_candidates):
        """Sensors beat intel: discard reports contradicting proven facts.
        Returns the reports dropped this call."""
        cands = set(file_candidates)
        bad = []
        for r in self.reports:
            c = r["cell"]
            if (r["claim"] == "MINE" and c in proven_safe) or \
               (r["claim"] == "CLEAR" and c in proven_mines) or \
               (r["claim"] == "FILE" and c not in cands):
                bad.append(r)
        if bad:
            self.reports = [r for r in self.reports if r not in bad]
            self.dropped.extend(bad)
            self._rebuild()
        return bad

    def summary(self):
        top = sorted(CELLS, key=lambda c: -self.pf[c])[:3]
        trusted = ["%s %s%s q=%.2f" % (r["id"], r["claim"], r["cell"], r["q"])
                   for r in self.reports if r["trusted"]]
        return "threshold=%.2f trusted=[%s] top file cells=%s" % (
            self.threshold, ", ".join(trusted),
            ", ".join("%s:%.2f" % (c, self.pf[c]) for c in top))


    def grid(self, which="file"):
        """Belief map as text rows (north at the top), values in percent."""
        f = self.p_file if which == "file" else self.p_mine
        rows = ["P(%s) %%   " % which + " ".join("%4d" % c for c in range(1, SIZE + 1))]
        for r in range(SIZE, 0, -1):
            rows.append("row %d    " % r + " ".join("%4.0f" % (100 * f((r, c))) for c in range(1, SIZE + 1)))
        return rows


def build_beliefs(data_path, map_path):
    """data_path / map_path: functions name -> file path (as sim.data_path / sim.map_path)."""
    model, X, y = train_classifier(data_path("intel_history.csv"))
    threshold = choose_threshold(X, y)
    live = pd.read_csv(map_path("intel_live.csv"))
    q = model.predict_proba(features(live))[:, 1] if len(live) else []
    reports = [{"id": row["report_id"], "cell": (int(row["row"]), int(row["col"])),
                "claim": row["claim"], "q": float(qi), "trusted": bool(qi >= threshold)}
               for (_, row), qi in zip(live.iterrows(), q)]
    reg, sigma = fit_signal_regression(data_path("ping_calibration.csv"))
    trilat = trilaterate(reg, sigma, pd.read_csv(map_path("listening_posts.csv")))
    pingp = ping_prior(cluster_pings(map_path("sigint_pings.csv")))
    return Beliefs(reports, threshold, trilat, pingp)


def load(sim):
    return build_beliefs(sim.data_path, sim.map_path)


# ---- bonus: MLP comparison -----------------------------------------------
MLP_CONFIGS = [(8,), (16,), (32, 16)]


def make_mlp(hidden, alpha=1e-2):
    from sklearn.neural_network import MLPClassifier
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha,
                                       max_iter=3000, random_state=0))


# ---- offline report ----------------------------------------------------
def report(kit_dir):
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, classification_report

    data = os.path.join(kit_dir, "data")
    model, X, y = train_classifier(os.path.join(data, "intel_history.csv"))
    p = cv_probabilities(X, y)
    costs = threshold_costs(p, y)
    best = min(costs)
    t = best[1]
    auc = roc_auc_score(y, p)
    print("== Classifier: logistic regression, 5-fold out-of-fold predictions on %d reports" % len(y))
    print("AUC = %.3f" % auc)
    for tt in (0.5, t):
        print("-- threshold %.2f  confusion matrix [[TN FP] [FN TP]]:" % tt)
        print(confusion_matrix(y, p >= tt))
        print(classification_report(y, p >= tt, digits=3))
    print("cost-optimal threshold %.2f: cost %d (FP=%d, FN=%d)  vs t=0.50: cost %d" % (
        t, best[0], best[2], best[3], [c for c in costs if c[1] == 0.5][0][0]))
    coefs = dict(zip(X.columns, model[-1].coef_[0]))
    print("standardised coefficients:", {k: round(v, 2) for k, v in coefs.items()})

    # ---- bonus: MLP comparison (same folds, same features) ----
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    lr_cost = min(threshold_costs(p, y))[0]
    print("\n== Bonus: MLP vs logistic regression (5-fold out-of-fold)")
    print("%-22s %6s %6s %10s %8s %8s" % ("model", "AUC", "acc", "best cost", "A AUC", "B AUC"))
    live_sets = []
    for m in ("map_A", "map_B"):
        live = pd.read_csv(os.path.join(kit_dir, "maps", m, "intel_live.csv"))
        live_sets.append((features(live), json.load(open(os.path.join(kit_dir, "maps", m + ".json")))["intel_truth"]))

    def live_aucs(fitted):
        return [roc_auc_score(tr, fitted.predict_proba(Xl)[:, 1]) for Xl, tr in live_sets]

    a, b = live_aucs(model)
    print("%-22s %6.3f %6.3f %10d %8.3f %8.3f" % ("logistic regression", auc, np.mean((p >= 0.5) == y), lr_cost, a, b))
    best_mlp = None
    for hidden in MLP_CONFIGS:
        pm = cross_val_predict(make_mlp(hidden), X, y, cv=cv, method="predict_proba")[:, 1]
        am = roc_auc_score(y, pm)
        a, b = live_aucs(make_mlp(hidden).fit(X, y))
        name = "MLP %s" % (hidden,)
        print("%-22s %6.3f %6.3f %10d %8.3f %8.3f" % (name, am, np.mean((pm >= 0.5) == y),
                                                     min(threshold_costs(pm, y))[0], a, b))
        if best_mlp is None or am > best_mlp[0]:
            best_mlp = (am, name, pm)

    # ROC: categorical slot 1 (blue) = chosen model, slot 2 (orange) = best MLP.
    BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#8a8a8a"
    fpr, tpr, thr = roc_curve(y, p)
    k = int(np.argmin(np.abs(thr - t)))
    fpr2, tpr2, _ = roc_curve(y, best_mlp[2])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color=BLUE, lw=2, label="Logistic regression (AUC %.3f)" % auc)
    ax.plot(fpr2, tpr2, color=ORANGE, lw=2, label="%s (AUC %.3f)" % (best_mlp[1], best_mlp[0]))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=MUTED, label="Chance")
    ax.scatter([fpr[k]], [tpr[k]], s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate("threshold %.2f\nFPR %.2f, TPR %.2f" % (t, fpr[k], tpr[k]), (fpr[k], tpr[k]),
                xytext=(14, -30), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("False positive rate", color=INK)
    ax.set_ylabel("True positive rate", color=INK)
    ax.set_title("Intel reliability: ROC (out-of-fold)", color=INK, loc="left")
    ax.grid(color="#e7e7e7", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(kit_dir, "roc_curve.png"), dpi=130)
    plt.close(fig)
    print("saved roc_curve.png")

    reg, sigma = fit_signal_regression(os.path.join(data, "ping_calibration.csv"))
    cal = pd.read_csv(os.path.join(data, "ping_calibration.csv"))
    r2 = reg.score(cal[["distance", "foliage"]].values, cal["strength_dbm"].values)
    print("\n== Regression: strength_dbm = %.2f %+.2f*distance %+.2f*foliage   R^2=%.3f  sigma_dist=%.2f cells"
          % (reg.intercept_, reg.coef_[0], reg.coef_[1], r2, sigma))

    for m in ("map_A", "map_B"):
        mdir = os.path.join(kit_dir, "maps", m)
        truth = json.load(open(os.path.join(kit_dir, "maps", m + ".json")))
        f = tuple(truth["file"])
        posts = pd.read_csv(os.path.join(mdir, "listening_posts.csv"))
        posts["est_dist"] = post_distances(reg, posts).round(2)
        tri = trilaterate(reg, sigma, posts)
        clusters = cluster_pings(os.path.join(mdir, "sigint_pings.csv"))
        live = pd.read_csv(os.path.join(mdir, "intel_live.csv"))
        q = model.predict_proba(features(live))[:, 1]
        acc = np.mean((q >= t) == np.array(truth["intel_truth"]))
        live_auc = roc_auc_score(truth["intel_truth"], q)
        print("\n== %s (true file %s)" % (m, f))
        print(posts[["post_id", "row", "col", "foliage", "strength_dbm", "est_dist"]].to_string(index=False))
        print("trilateration top cells:", [(c, round(tri[c], 2)) for c in sorted(tri, key=lambda c: -tri[c])[:3]])
        print("ping clusters (row, col, size):", [(round(r, 2), round(c, 2), n) for r, c, n, _ in clusters])
        print("live intel: AUC %.3f, accuracy at threshold %.3f (checked against intel_truth, never used by the agent)"
              % (live_auc, acc))

    belief_map_figure(kit_dir)


def belief_map_figure(kit_dir):
    """Bonus: pre-mission belief map for each practice map. P(file) on a blue
    sequential ramp, P(mine) on an orange one; truth overlaid for evaluation."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    blues = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    oranges = LinearSegmentedColormap.from_list("seq_orange", ["#fef6f1", "#f9b892", "#f47230", "#b8501a", "#7a320d"])
    INK = "#1f1f1f"
    maps = ("map_A", "map_B")
    fig, axes = plt.subplots(2, 2, figsize=(9, 9.4))
    for row, m in enumerate(maps):
        mdir = os.path.join(kit_dir, "maps", m)
        bel = build_beliefs(lambda n: os.path.join(kit_dir, "data", n), lambda n, d=mdir: os.path.join(d, n))
        truth = json.load(open(os.path.join(kit_dir, "maps", m + ".json")))
        fcell, mines = tuple(truth["file"]), {tuple(x) for x in truth["mines"]}
        for col, (which, cmap, fn) in enumerate((("file", blues, bel.p_file), ("mine", oranges, bel.p_mine))):
            ax = axes[row][col]
            grid = np.array([[fn((r, c)) for c in range(1, SIZE + 1)] for r in range(SIZE, 0, -1)])
            vmax = max(grid.max(), 1e-9)
            im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax)
            for gy, r in enumerate(range(SIZE, 0, -1)):
                for gx, c in enumerate(range(1, SIZE + 1)):
                    v = grid[gy, gx]
                    dark = v > 0.55 * vmax
                    txt = ""
                    if v >= (0.05 if which == "file" else 0.15):
                        txt = "%.0f%%" % (100 * v) if v >= 0.01 else ""
                    mark = "F" if (which == "file" and (r, c) == fcell) else ("M" if which == "mine" and (r, c) in mines else "")
                    if mark:
                        ax.add_patch(plt.Rectangle((gx - 0.5, gy - 0.5), 1, 1, fill=False, ec=INK, lw=2))
                        txt = mark + ("\n" + txt if txt else "")
                    if (r, c) == (1, 1):
                        txt = "MP" + ("\n" + txt if txt else "")
                    if txt:
                        ax.text(gx, gy, txt, ha="center", va="center", fontsize=8,
                                color="white" if dark else INK)
            ax.set_xticks(range(SIZE)); ax.set_xticklabels(range(1, SIZE + 1), fontsize=8)
            ax.set_yticks(range(SIZE)); ax.set_yticklabels(range(SIZE, 0, -1), fontsize=8)
            ax.set_xlabel("col", fontsize=8, color=INK); ax.set_ylabel("row", fontsize=8, color=INK)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title("%s: P(%s)" % (m.replace("_", " "), which), loc="left", fontsize=10, color=INK)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7)
            cb.outline.set_visible(False)
    fig.suptitle("Pre-mission belief map (boxed: true file F / true mines M, for evaluation only)",
                 fontsize=10, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(kit_dir, "belief_map.png"), dpi=130)
    plt.close(fig)
    print("saved belief_map.png")


if __name__ == "__main__":
    report(os.path.dirname(os.path.abspath(__file__)))
