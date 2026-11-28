"""
Operation DEAD DROP - agent.

Entry point required by the scorer: run(sim).
Holds the main loop, BFS planner, target choice, risk decision and trace.log writer.
Logic lives in logic.py, ML/intel in intel.py.
"""
import os
from collections import deque

from sim import MP, manhattan, neighbours

import logic
import intel

TRACE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trace.log")

# Briefing cost table: mine -50, file not retrieved -30. With no provably safe move,
# holding still costs 30 for certain; stepping into a cell with mine probability p
# costs 50 with probability p and otherwise keeps the mission alive.
# Take the risk while 50p < 30, i.e. p < 0.6.
MAX_RISK = 0.6


# ---- planning ----------------------------------------------------------
STEP = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}


def bfs(start, goal, allowed):
    """Shortest path start -> goal moving only through cells in `allowed`.
    `goal` must itself be in `allowed` (the caller decides what is safe).
    Returns list of directions ("N"/"E"/"S"/"W"), or None if unreachable."""
    allowed = set(allowed) | {start}
    if goal not in allowed:
        return None
    if start == goal:
        return []
    parent = {start: None}
    frontier = deque([start])
    while frontier:
        cell = frontier.popleft()
        for d, (dr, dc) in STEP.items():
            nxt = (cell[0] + dr, cell[1] + dc)
            if nxt in parent or nxt not in allowed:
                continue
            parent[nxt] = (cell, d)
            if nxt == goal:
                path = []
                while parent[nxt] is not None:
                    nxt, d = parent[nxt]
                    path.append(d)
                return path[::-1]
            frontier.append(nxt)
    return None


def bfs_dist(start, allowed):
    """Distances from start to every reachable cell in `allowed`."""
    allowed = set(allowed) | {start}
    dist = {start: 0}
    q = deque([start])
    while q:
        cell = q.popleft()
        for n in neighbours(cell):
            if n in allowed and n not in dist:
                dist[n] = dist[cell] + 1
                q.append(n)
    return dist


def move(cell, d):
    return (cell[0] + STEP[d][0], cell[1] + STEP[d][1])


# ---- trace -------------------------------------------------------------
class Tracer:
    """Writes one block per step: percept, TELL, ASK, proof, action."""

    def __init__(self, path=None, map_name=""):
        self.f = open(path or TRACE_FILE, "w", encoding="utf-8")
        self.n = 0
        self.listener = None    # optional recorder for demo.py (replay UI); unused by the scorer
        self.state = None       # function returning the KB's current view, for the recorder
        w = self.f.write
        w("OPERATION DEAD DROP - proof trace  map=%s\n" % map_name)
        w("Level 1: propositional KB (Mine_r_c, File_r_c, Tremor_r_c, Strong/Weak/NoSig_r_c),\n"
          "         ASK by resolution refutation.\n")
        w("Level 2: first-order Horn rules, forward chaining (FC) after every percept,\n"
          "         backward chaining (BC) proof for every move:\n")
        for r in logic.horn_rules():
            w("         %s\n" % r)
        w("Legend: TELL = facts told this step, FC = facts newly derived by forward chaining,\n"
          "        PROOF[BC] = first-order proof tree, PROOF[RES] = propositional resolution proof.\n")

    def note(self, title, lines):
        self.f.write("\n----- %s -----\n" % title)
        for line in lines:
            self.f.write("         %s\n" % line)
        if self.listener:
            self.listener({"type": "note", "after_step": self.n, "title": title, "lines": list(lines)})

    def step(self, percept, told, asked, proof, action, note="", fc=None):
        self.n += 1
        if self.listener:
            rec = {"type": "step", "n": self.n, "percept": dict(percept), "told": list(told),
                   "fc": fc or "", "asked": [[q, str(a)] for q, a in asked], "decide": note,
                   "proof": list(proof), "action": action}
            if self.state:
                rec.update(self.state())
            self.listener(rec)
        w = self.f.write
        w("\n===== STEP %d =====\n" % self.n)
        w("PERCEPT  pos=%s tremor=%s signal=%s result=%s has_file=%s left=%d\n" % (
            percept["pos"], percept["tremor"], percept["signal"], percept["last_result"],
            percept["has_file"], percept["actions_left"]))
        w("TELL     %s\n" % ("; ".join(told) if told else "(nothing new)"))
        if fc:
            w("FC       %s\n" % fc)
        for q, ans in asked:
            w("ASK      %s -> %s\n" % (q, ans))
        if note:
            w("DECIDE   %s\n" % note)
        for line in proof:
            w("PROOF    %s\n" % line)
        w("ACTION   %s\n" % (action,))

    def close(self):
        self.f.close()


# ---- decision ----------------------------------------------------------
BETA = 3.0      # steps an expected 100% elimination of file candidates is worth


def file_weights(cands, beliefs):
    """P(file) over the KB's remaining candidates: belief map if we have one, else uniform."""
    if beliefs is None:
        return {c: 1.0 / len(cands) for c in cands}
    w = {c: beliefs.p_file(c) + 1e-6 for c in cands}
    z = sum(w.values())
    return {c: v / z for c, v in w.items()}


def expected_eliminated(cell, w):
    """A reading at `cell` splits the candidates by distance class
    (0 = picked up, 1 = STRONG, 2 = WEAK, 3+ = NONE). With class masses m_k,
    the expected surviving mass is sum(m_k^2), so the eliminated mass is 1 - that."""
    classes = {}
    for c, p in w.items():
        k = min(manhattan(cell, c), 3)
        classes[k] = classes.get(k, 0.0) + p
    return 1.0 - sum(m * m for m in classes.values())


def mine_prior(kb, cell, safe, beliefs):
    if beliefs is not None:
        return beliefs.p_mine(cell)
    mines = kb.mine_cells()
    unknown = [c for c in logic.ALL_CELLS if c not in safe and c not in mines]
    return max(0.0, logic.MAX_MINES - len(mines)) / max(1, len(unknown))


def mine_risk(kb, cell, safe, beliefs):
    """Estimated P(mine) for an unproven cell. If it borders a trembling cell whose
    tremor no proven mine explains, at least one of that cell's unproven neighbours
    is a mine: share that between them in proportion to their priors (tightest
    constraint wins). Otherwise use the prior (belief map or uniform)."""
    mines = kb.mine_cells()
    local = None
    for y in neighbours(cell):
        if kb.prop.known((logic.sym("Tremor", y), True)):
            nb = neighbours(y)
            if any(n in mines for n in nb):
                continue
            open_nb = [n for n in nb if n not in safe]
            pri = {n: mine_prior(kb, n, safe, beliefs) + 1e-6 for n in open_nb}
            p = pri[cell] / sum(pri.values())
            local = p if local is None else max(local, p)
    return mine_prior(kb, cell, safe, beliefs) if local is None else local


def choose_target(pos, visited, has_file, left, kb, beliefs):
    """Returns (target, path, note, risky).
    has file -> MP via visited cells; file proven -> file cell;
    else proven-safe cell ruling out most file candidates per step;
    else nearest unvisited safe cell (new tremor info);
    else (no safe move) lowest-risk unproven cell, if worth it."""
    safe = kb.safe_cells()
    if has_file:
        # Visited cells are a subset of proven-safe cells, so this route is just
        # as provable as "along visited cells" and never longer.
        return MP, bfs(pos, MP, safe | visited), "carry file home along proven-safe cells", False

    cands = kb.file_candidates()
    dist = bfs_dist(pos, safe)

    if len(cands) == 1 and cands[0] in dist:
        f = cands[0]
        return f, bfs(pos, f, safe), "file cell proven: %s" % (f,), False

    # Cost of a target t = steps to reach it + expected steps from t to the file
    #                      - BETA * expected share of file candidates its reading rules out.
    # Only cells that can teach us something qualify: a signal gain, or an unproven
    # neighbour (new tremor information).
    w = file_weights(cands, beliefs)
    best, best_cost, best_gain = None, None, 0.0
    for cell, d in dist.items():
        if d == 0 or cell in visited:
            continue
        gain = expected_eliminated(cell, w)
        frontier = any(n not in safe for n in neighbours(cell))
        if gain <= 1e-9 and not frontier:
            continue
        cost = d + sum(p * manhattan(cell, c) for c, p in w.items()) - BETA * gain
        if best_cost is None or cost < best_cost:
            best, best_cost, best_gain = cell, cost, gain
    if best is not None:
        return best, bfs(pos, best, safe), \
            "lowest expected cost %.2f (rules out %.0f%% of file belief, %d candidates)" % (
                best_cost, 100 * best_gain, len(cands)), False

    # No provably safe move left: calculated risk.
    options = []
    for c in logic.ALL_CELLS:
        if c in safe or c in kb.mine_cells():
            continue
        entry = [n for n in neighbours(c) if n in dist]
        if not entry:
            continue
        via = min(entry, key=lambda n: dist[n])
        p = mine_risk(kb, c, safe, beliefs)
        pf = 1.0 / len(cands) if c in cands else 0.0
        options.append((p - 0.1 * pf, dist[via] + 1, c, via, p))
    if not options:
        return None, None, "no reachable cell", False
    options.sort()
    _, _, c, via, p = options[0]
    if p >= MAX_RISK:
        return None, None, "best unproven cell %s has P(mine)=%.2f >= %.2f: hold" % (c, p, MAX_RISK), False
    path = bfs(pos, via, safe) + [d for d in STEP if move(via, d) == c]
    return c, path, "RISK: no provably safe move; %s has lowest P(mine)=%.2f < %.2f" % (c, p, MAX_RISK), True


# ---- proofs for the trace ----------------------------------------------
def summarise_fc(new):
    """Group newly forward-chained facts by predicate for one trace line."""
    if not new:
        return ""
    groups = {}
    for f in new:
        groups.setdefault(f[0], []).append(f)
    parts = []
    for pred, fs in groups.items():
        if len(fs) <= 6:
            parts.append(", ".join(logic.fmt_atom(f) for f in fs))
        else:
            parts.append("%s x%d" % (pred, len(fs)))
    return "; ".join(parts)


def move_proof(kb, nxt, asked):
    """Prove Safe(next cell): first-order backward chaining (Level 2) and
    propositional resolution refutation (Level 1). Empty list = unproven."""
    proof = []
    ok_bc, bc = kb.horn.backward_chain(("Safe", nxt))
    asked.append(("Safe(%s) by BC" % logic.fmt_term(nxt), ok_bc))
    proof += ["[BC] " + l for l in bc]
    ok_res, res = kb.ask_safe(nxt)
    asked.append(("¬Mine_%d_%d by resolution" % nxt, ok_res))
    proof += ["[RES] " + l for l in res]
    if ok_res and not ok_bc:
        proof.insert(0, "(Horn rules cannot derive this one; resolution proof below)")
    return proof if (ok_bc or ok_res) else []


def showcases(kb, tracer, shown, percept):
    """Level 2 item 4: one full resolution proof of a non-trivial deduction,
    logged the first time the file is pinned by readings (before pickup) and
    the first time a mine is proven. Retrievable? is answered once when it holds."""
    cands = kb.file_candidates()
    if "file" not in shown and len(cands) == 1 and not percept["has_file"]:
        lit = (logic.sym("File", cands[0]), True)
        lines = kb.prop.pure_refutation(lit)
        if lines:
            shown.add("file")
            tracer.note("SHOWCASE RESOLUTION PROOF: file pinned to %s from the readings" % (cands[0],), lines)
    mines = sorted(kb.mine_cells())
    if "mine" not in shown and mines:
        lines = kb.prop.pure_refutation((logic.sym("Mine", mines[0]), True))
        if lines:
            shown.add("mine")
            tracer.note("SHOWCASE RESOLUTION PROOF: mine at %s" % (mines[0],), lines)
    file_at = [f[1] for f in kb.horn.by_pred.get("FileAt", ())]
    if "retrievable" not in shown and any(("Reachable", c) in kb.horn.facts for c in file_at):
        ok, lines = kb.horn.backward_chain(("Retrievable",))
        if ok:
            shown.add("retrievable")
            tracer.note("BACKWARD CHAINING: Retrievable?  -> True", lines)


# ---- main loop ---------------------------------------------------------
def run(sim, recorder=None):
    """recorder: optional callback used by demo.py to build the replay UI.
    The organisers' scorer calls run(sim), which behaves exactly as before."""
    percept = sim.reset()
    kb = logic.WorldKB()
    tracer = Tracer(map_name=getattr(sim, "name", ""))
    visited = {percept["pos"]}
    beliefs = None
    if recorder:
        tracer.listener = recorder
        tracer.state = lambda: {
            "visited": sorted(visited), "safe": sorted(kb.safe_cells()),
            "mines": sorted(kb.mine_cells()), "candidates": kb.file_candidates(),
            "p_file": {"%d,%d" % c: round(beliefs.p_file(c), 4) for c in logic.ALL_CELLS} if beliefs else None,
        }
    try:
        beliefs = intel.load(sim)      # belief layer only, never hard KB facts
        tracer.f.write("INTEL    %s\n" % beliefs.summary())
        tracer.note("PRE-MISSION BELIEF MAP (intel + regression + clustering; priors only, never KB facts)",
                    beliefs.grid("file") + [""] + beliefs.grid("mine"))
    except Exception as e:             # missing files / libraries: run on logic alone
        beliefs = None
        tracer.f.write("INTEL    unavailable (%s: %s) - logic only\n" % (type(e).__name__, e))
    shown = set()
    try:
        while not percept["mission_over"]:
            pos = percept["pos"]
            visited.add(pos)
            told = kb.tell_percept(percept)
            asked = [("safe cells", len(kb.safe_cells())),
                     ("mines", sorted(kb.mine_cells())),
                     ("file candidates", len(kb.file_candidates()))]
            if beliefs is not None:
                for r in beliefs.drop_contradicted(kb.safe_cells(), kb.mine_cells(),
                                                   kb.file_candidates()):
                    told.append("DROP intel %s %s%s (contradicted by sensors)" % (
                        r["id"], r["claim"], r["cell"]))
            fc = summarise_fc(kb.fc_new)
            showcases(kb, tracer, shown, percept)

            if percept["has_file"] and pos == MP:
                action = ("EXTRACT",)
                ok, proof = kb.horn.backward_chain(("Retrievable",))
                asked.append(("Retrievable? (BC)", ok))
                proof = ["Holding(file) ∧ At(MP) ⇒ EXTRACT"] + ["[BC] " + l for l in proof[:3]]
                tracer.step(percept, told, asked, proof, action, fc=fc)
                percept = sim.step(action)
                continue

            target, path, note, risky = choose_target(
                pos, visited, percept["has_file"], percept["actions_left"], kb, beliefs)
            if not path:
                tracer.step(percept, told, asked, [], "STOP", note, fc=fc)
                break
            nxt = move(pos, path[0])
            proof = move_proof(kb, nxt, asked)
            if not proof:
                proof = ["UNPROVEN cell entered as a calculated risk: " + note]
            action = ("MOVE", path[0])
            tracer.step(percept, told, asked, proof, action, "target %s: %s" % (target, note), fc=fc)
            percept = sim.step(action)
        if percept["mission_over"]:
            tracer.step(percept, kb.tell_percept(percept) if percept["agent_alive"] else [],
                        [], [], "MISSION OVER (%s)" % percept["last_result"])
    finally:
        tracer.close()
