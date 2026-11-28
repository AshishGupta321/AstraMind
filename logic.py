"""
Knowledge base and inference (own code, no external logic libraries).

Level 1 - propositional:
    symbols Mine_r_c, File_r_c; percept rules as CNF clauses;
    TELL / ASK by resolution refutation (restricted to relevant clauses).
Level 2 - first-order Horn clauses:
    unification with substitution, forward chaining, backward chaining
    returning a proof tree; one showcase resolution proof.
"""
from collections import defaultdict
from itertools import combinations

from sim import MP, SIZE, manhattan, neighbours

ALL_CELLS = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
MAX_MINES = 5   # briefing: 3 to 5 mines


# ======================================================================
# Level 1: propositional KB
# ======================================================================
# A literal is (symbol, polarity), e.g. ("Mine_3_4", False) means ¬Mine_3_4.
# A clause is a frozenset of literals (a disjunction).

def sym(kind, cell):
    return "%s_%d_%d" % (kind, cell[0], cell[1])


def neg(lit):
    return (lit[0], not lit[1])


def lit_str(lit):
    return ("" if lit[1] else "¬") + lit[0]


def clause_str(clause):
    if not clause:
        return "{}"
    return " ∨ ".join(lit_str(l) for l in sorted(clause))


def ring(cell, d):
    return [c for c in ALL_CELLS if manhattan(cell, c) == d]


class PropKB:
    """Clause store with TELL / ASK.

    TELL adds clauses and keeps the unit-resolution closure up to date:
    whenever every literal but one in a clause is false, the remaining
    literal is derived (one resolution step per false literal). Each derived
    unit remembers its clause and antecedents, so it can be turned into a proof.

    ASK(l) is resolution refutation: add ¬l and look for the empty clause.
    It first checks the unit closure, then falls back to a bounded
    set-of-support search over the residual clauses.
    """

    def __init__(self):
        self.clauses = []                 # clause id -> frozenset
        self.labels = []                  # clause id -> where it came from
        self.index = defaultdict(list)    # literal -> clause ids containing it
        self.seen = {}                    # frozenset -> clause id
        self.units = {}                   # symbol -> (value, clause id, antecedent symbols)
        self.contradiction = None

    # ---- TELL --------------------------------------------------------
    def tell(self, clauses, label=""):
        queue = []
        for cl in clauses:
            cl = frozenset(cl)
            if cl in self.seen or any(neg(l) in cl for l in cl):
                continue
            cid = len(self.clauses)
            self.clauses.append(cl)
            self.labels.append(label)
            self.seen[cl] = cid
            for l in cl:
                self.index[l].append(cid)
            self._check(cid, queue)
        self._propagate(queue)

    def value(self, lit):
        """True / False if the closure decides lit, else None."""
        u = self.units.get(lit[0])
        return None if u is None else (u[0] == lit[1])

    def _check(self, cid, queue):
        open_lits = []
        for l in self.clauses[cid]:
            v = self.value(l)
            if v is True:
                return
            if v is None:
                open_lits.append(l)
        if not open_lits:
            self.contradiction = self.contradiction or cid
        elif len(open_lits) == 1:
            l = open_lits[0]
            ante = [x[0] for x in self.clauses[cid] if x != l]
            self.units[l[0]] = (l[1], cid, ante)
            queue.append(neg(l))          # this literal just became false

    def _propagate(self, queue):
        while queue:
            false_lit = queue.pop()
            for cid in self.index.get(false_lit, ()):
                self._check(cid, queue)

    # ---- ASK ---------------------------------------------------------
    def ask(self, lit, budget=300, max_len=6):
        """Is lit entailed? Returns (proved, proof_lines)."""
        v = self.value(lit)
        if v is True:
            return True, self._unit_proof(lit)
        if v is False:
            return False, []
        return self._sos_refute(lit, budget, max_len)

    def known(self, lit):
        """Cheap check against the unit closure only (no proof)."""
        return self.value(lit) is True

    def _cl(self, cid):
        lab = self.labels[cid]
        return "C%d %s{%s}" % (cid, "[%s] " % lab if lab else "", clause_str(self.clauses[cid]))

    def _unit_proof(self, lit):
        lines, done = [], set()

        def explain(s):
            if s in done:
                return
            done.add(s)
            val, cid, ante = self.units[s]
            for a in ante:
                explain(a)
            got = lit_str((s, val))
            if ante:
                uses = ", ".join(lit_str((a, self.units[a][0])) for a in ante)
                lines.append("%s  <=  resolve %s with %s" % (got, self._cl(cid), uses))
            else:
                lines.append("%s  <=  %s" % (got, self._cl(cid)))

        explain(lit[0])
        lines.append("negated goal {%s} + %s  =>  {}   QED" % (lit_str(neg(lit)), lit_str(lit)))
        return lines

    def support(self, lit):
        """Clause ids used by the unit-closure derivation of lit."""
        cids, stack, done = set(), [lit[0]], set()
        while stack:
            s = stack.pop()
            if s in done:
                continue
            done.add(s)
            _, cid, ante = self.units[s]
            cids.add(cid)
            stack.extend(ante)
        return cids

    def pure_refutation(self, lit, budget=20000, max_len=12):
        """Showcase: plain resolution refutation (no unit shortcuts) over only the
        clauses lit's derivation used, starting from the negated goal (set of support).
        Shortest clauses are resolved first. Returns proof lines or []."""
        if not self.known(lit):
            return []
        import heapq
        kb = [self.clauses[c] for c in sorted(self.support(lit))]
        names = {cl: "C%d" % c for c, cl in zip(sorted(self.support(lit)), kb)}
        start = frozenset([neg(lit)])
        names[start] = "G"
        parent = {start: None}
        heap, n = [(1, 0, start)], 0
        made = 0
        while heap and made < budget:
            _, _, c = heapq.heappop(heap)
            for other in kb + [x for x in parent if x is not c]:
                for l in c:
                    if neg(l) not in other:
                        continue
                    res = (c - {l}) | (other - {neg(l)})
                    if any(neg(x) in res for x in res) or res in parent or len(res) > max_len:
                        continue
                    parent[res] = (c, other)
                    made += 1
                    if not res:
                        return self._pure_proof(lit, res, parent, names, kb)
                    n += 1
                    heapq.heappush(heap, (len(res), n, res))
        return []

    def _pure_proof(self, lit, empty, parent, names, kb):
        order, seen = [], set()

        def walk(c):
            if c in seen or parent.get(c) is None:
                return
            seen.add(c)
            a, b = parent[c]
            walk(a)
            walk(b)
            order.append(c)
        walk(empty)
        lines = ["goal %s; negated goal G = {%s}" % (lit_str(lit), lit_str(neg(lit)))]
        lines.append("input clauses:")
        used = {x for c in order for x in parent[c] if parent.get(x) is None and x in names}
        for cl in kb:
            if cl in used:
                lines.append("  %s [%s] {%s}" % (names[cl], self.labels[self.seen[cl]], clause_str(cl)))
        for i, c in enumerate(order, 1):
            names[c] = "R%d" % i
            a, b = parent[c]
            body = "{%s}" % clause_str(c) if c else "{} (empty clause)"
            lines.append("%s = resolve(%s, %s) = %s" % (names[c], names[a], names[b], body))
        lines.append("empty clause derived, so KB ⊨ %s   QED" % lit_str(lit))
        return lines

    def _residual(self, cid):
        """Clause with literals made false by the closure removed; None if satisfied."""
        out = []
        for l in self.clauses[cid]:
            v = self.value(l)
            if v is True:
                return None
            if v is None:
                out.append(l)
        return frozenset(out)

    def _sos_refute(self, lit, budget, max_len):
        """Set-of-support resolution: every resolvent has at least one parent in
        the SOS (the negated goal and its descendants). The other parent is a KB
        clause (simplified by the unit closure) or an earlier SOS clause."""
        start = frozenset([neg(lit)])
        sos, parent = [start], {start: None}
        made = 0
        i = 0
        while i < len(sos) and made < budget:
            c = sos[i]
            i += 1
            for l in c:
                partners = []
                for cid in self.index.get(neg(l), ()):
                    r = self._residual(cid)
                    if r is not None and neg(l) in r:
                        partners.append((r, ("kb", cid)))
                for s in sos[:i - 1]:
                    if neg(l) in s:
                        partners.append((s, ("sos", s)))
                for r, src in partners:
                    res = (c - {l}) | (r - {neg(l)})
                    if any(neg(x) in res for x in res):
                        continue
                    if res in parent or len(res) > max_len:
                        continue
                    parent[res] = (c, src)
                    made += 1
                    if not res:
                        return True, self._sos_proof(lit, res, parent)
                    sos.append(res)
        return False, []

    def _sos_proof(self, lit, empty, parent):
        order, done = [], set()

        def walk(c):
            if c in done or parent.get(c) is None:
                return
            done.add(c)
            prev, src = parent[c]
            walk(prev)
            if src[0] == "sos":
                walk(src[1])
            order.append(c)
        walk(empty)
        lines = ["negated goal {%s}" % lit_str(neg(lit))]
        for c in order:
            prev, src = parent[c]
            other = ("residual of " + self._cl(src[1])) if src[0] == "kb" else "{%s}" % clause_str(src[1])
            got = "{%s}" % clause_str(c) if c else "{} (empty clause)"
            lines.append("{%s} + %s  =>  %s" % (clause_str(prev), other, got))
        lines.append("empty clause reached   QED (closure facts used to simplify KB clauses)")
        return lines


def percept_clauses(pos, tremor, signal):
    """CNF for one percept at pos, as a list of (label, clauses).

    Tremor_p  <=> Mine in some neighbour of p
    Strong_p  <=> file at distance exactly 1      (only one file exists, so
    Weak_p    <=> file at distance exactly 2       a STRONG / WEAK reading also
    NoSig_p   <=> no file at distance 1 or 2       excludes every other cell)
    Signal rules are only told while the file is not being carried.
    """
    out = []
    T = sym("Tremor", pos)
    nb = [sym("Mine", n) for n in neighbours(pos)]
    rule = [[(T, False)] + [(m, True) for m in nb]] + [[(T, True), (m, False)] for m in nb]
    out.append(("tremor rule %s" % (pos,), rule))
    out.append(("percept %s" % (pos,), [[(T, bool(tremor))]]))

    if signal is None:
        return out
    r1 = ring(pos, 1)
    r2 = ring(pos, 2)
    S, W, N = sym("Strong", pos), sym("Weak", pos), sym("NoSig", pos)
    rules = []
    for s, ring_cells in ((S, r1), (W, r2)):
        inside = set(ring_cells)
        rules.append([(s, False)] + [(sym("File", c), True) for c in ring_cells])
        for c in ALL_CELLS:
            f = sym("File", c)
            rules.append([(s, True), (f, False)] if c in inside else [(s, False), (f, False)])
    near = r1 + r2
    rules.append([(N, True)] + [(sym("File", c), True) for c in near])
    for c in near:
        rules.append([(N, False), (sym("File", c), False)])
    out.append(("signal rule %s" % (pos,), rules))
    out.append(("percept %s" % (pos,), [[(S, signal == "STRONG")],
                                        [(W, signal == "WEAK")],
                                        [(N, signal == "NONE")]]))
    return out


def static_clauses():
    """Background knowledge as a list of (label, clauses)."""
    out = []
    out.append(("MP clear", [[(sym("Mine", c), False)] for c in (MP, (1, 2), (2, 1))]))
    out.append(("no cell holds both",
                [[(sym("Mine", c), False), (sym("File", c), False)] for c in ALL_CELLS]))
    out.append(("at least one file", [[(sym("File", c), True) for c in ALL_CELLS]]))
    out.append(("at most one file",
                [[(sym("File", a), False), (sym("File", b), False)]
                 for a, b in combinations(ALL_CELLS, 2)]))
    return out


# ======================================================================
# Level 2: first-order Horn clauses
# ======================================================================
# Atoms are tuples (predicate, arg1, ...). Constants are cells such as (3, 4)
# or small ints; variables are strings starting with '?'.

def is_var(t):
    """Variables are strings starting with '?', e.g. '?x'."""
    return isinstance(t, str) and t.startswith("?")


def subst(theta, t):
    if is_var(t):
        return subst(theta, theta[t]) if t in theta else t
    if isinstance(t, tuple):
        return tuple(subst(theta, a) for a in t)
    return t


def occurs(v, t, theta):
    if v == t:
        return True
    if is_var(t) and t in theta:
        return occurs(v, theta[t], theta)
    if isinstance(t, tuple):
        return any(occurs(v, a, theta) for a in t)
    return False


def occurs_var(t):
    if is_var(t):
        return True
    return isinstance(t, tuple) and any(occurs_var(a) for a in t)


def unify(x, y, theta):
    """Return substitution dict unifying x and y under theta, or None."""
    if theta is None:
        return None
    if x == y:
        return theta
    if is_var(x):
        return _unify_var(x, y, theta)
    if is_var(y):
        return _unify_var(y, x, theta)
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for a, b in zip(x, y):
            theta = unify(a, b, theta)
            if theta is None:
                return None
        return theta
    return None


def _unify_var(v, x, theta):
    if v in theta:
        return unify(theta[v], x, theta)
    if is_var(x) and x in theta:
        return unify(v, theta[x], theta)
    if occurs(v, x, theta):
        return None
    t = dict(theta)
    t[v] = x
    return t


def fmt_term(t):
    if isinstance(t, tuple) and len(t) == 2 and all(isinstance(a, int) for a in t):
        return "[%d,%d]" % t
    return str(t)


def fmt_atom(a):
    return "%s(%s)" % (a[0], ",".join(fmt_term(x) for x in a[1:]))


def fmt_theta(theta):
    return "{%s}" % ", ".join("%s/%s" % (k, fmt_term(subst(theta, v)))
                              for k, v in sorted(theta.items()) if "_" not in k)


class Rule:
    def __init__(self, name, head, body):
        self.name, self.head, self.body = name, head, body

    def __str__(self):
        return "%s: %s ⇐ %s" % (self.name, fmt_atom(self.head),
                                " ∧ ".join(fmt_atom(b) for b in self.body))


def horn_rules():
    """First-order definite (Horn) clauses. Negative percepts are their own
    predicates (NoTremor, NoSignal) so every clause stays Horn."""
    R = Rule
    return [
        R("R1", ("Safe", "?x"), [("Visited", "?x")]),
        R("R2", ("Safe", "?x"), [("Visited", "?y"), ("NoTremor", "?y"), ("Adjacent", "?x", "?y")]),
        R("R3", ("Safe", "?x"), [("FileAt", "?x")]),
        R("R4", ("Safe", "?x"), [("AllMinesFound",), ("NotMine", "?x")]),
        R("R5", ("Mine", "?x"), [("Visited", "?y"), ("Tremor", "?y"), ("OnlyUnsafeNeighbour", "?x", "?y")]),
        R("R6", ("Eliminated", "?x"), [("Searched", "?x")]),
        R("R7", ("Eliminated", "?x"), [("Visited", "?y"), ("NoSignal", "?y"), ("Within2", "?x", "?y")]),
        R("R8", ("Eliminated", "?x"), [("Visited", "?y"), ("Strong", "?y"), ("NotDist", "?x", "?y", 1)]),
        R("R9", ("Eliminated", "?x"), [("Visited", "?y"), ("Weak", "?y"), ("NotDist", "?x", "?y", 2)]),
        R("R10", ("FileAt", "?x"), [("PickedUp", "?x")]),
        R("R11", ("FileAt", "?x"), [("OnlyCandidate", "?x")]),
        R("R12", ("Reachable", "?x"), [("Safe", "?x"), ("Adjacent", "?x", "?y"), ("Reachable", "?y")]),
        R("R13", ("Retrievable",), [("FileAt", "?x"), ("Reachable", "?x")]),
    ]


# ---- built-in predicates (procedural attachment) -----------------------
# Each takes the (partly bound) argument tuple and the HornKB, and returns the
# ground argument tuples that make it true. Geometry predicates are fixed facts
# about the grid; the last four read the facts already derived.

def _cells_for(t):
    return [t] if not is_var(t) else ALL_CELLS


def _b_adjacent(args, kb):
    x, y = args
    if not is_var(y):
        return [(n, y) for n in neighbours(y) if is_var(x) or n == x]
    return [(x2, n) for x2 in _cells_for(x) for n in neighbours(x2)]


def _b_within2(args, kb):
    x, y = args
    return [(a, b) for b in _cells_for(y) for a in _cells_for(x) if 1 <= manhattan(a, b) <= 2]


def _b_notdist(args, kb):
    x, y, k = args
    return [(a, b, k) for b in _cells_for(y) for a in _cells_for(x) if manhattan(a, b) != k]


def _b_only_unsafe(args, kb):
    x, y = args
    out = []
    for b in _cells_for(y):
        unsafe = [n for n in neighbours(b) if ("Safe", n) not in kb.facts]
        if len(unsafe) == 1 and (is_var(x) or unsafe[0] == x):
            out.append((unsafe[0], b))
    return out


def _b_only_candidate(args, kb):
    (x,) = args
    left = [c for c in ALL_CELLS if ("Eliminated", c) not in kb.facts]
    return [(left[0],)] if len(left) == 1 and (is_var(x) or left[0] == x) else []


def _b_all_mines_found(args, kb):
    return [()] if len(kb.by_pred.get("Mine", ())) >= MAX_MINES else []


def _b_not_mine(args, kb):
    (x,) = args
    return [(c,) for c in _cells_for(x) if ("Mine", c) not in kb.facts]


BUILTINS = {
    "Adjacent": _b_adjacent, "Within2": _b_within2, "NotDist": _b_notdist,
    "OnlyUnsafeNeighbour": _b_only_unsafe, "OnlyCandidate": _b_only_candidate,
    "AllMinesFound": _b_all_mines_found, "NotMine": _b_not_mine,
}


class HornKB:
    """Facts are ground atoms like ('Visited', (2,1)); rules are Horn clauses.

    forward_chain(): apply every rule until no new fact appears (fixpoint).
    backward_chain(q): goal-directed proof search from the base facts (percepts),
    with variable renaming (standardising apart) and loop checking. Returns a proof tree.
    """

    def __init__(self, rules=None):
        self.rules = rules or horn_rules()
        self.facts = {}                 # fact -> justification ("percept"/rule, theta, support)
        self.by_pred = defaultdict(list)
        self.base = set()
        self._fresh = 0

    def tell_fact(self, fact, why="percept"):
        if fact in self.facts:
            return False
        self.facts[fact] = (why, None, [])
        self.by_pred[fact[0]].append(fact)
        if why == "percept" or why == "background":
            self.base.add(fact)
        return True

    # ---- forward chaining ----------------------------------------------
    def _solve(self, body, theta):
        if not body:
            yield theta, []
            return
        first = subst(theta, body[0])
        if first[0] in BUILTINS:
            options = [(first[0],) + g for g in BUILTINS[first[0]](first[1:], self)]
        else:
            options = list(self.by_pred.get(first[0], ()))
        for fact in options:
            t = unify(first, fact, theta)
            if t is not None:
                for t2, sup in self._solve(body[1:], t):
                    yield t2, [fact] + sup

    def forward_chain(self):
        """Derive all Safe / Mine / Eliminated / FileAt / Reachable facts; return new ones."""
        new = []
        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                for theta, sup in list(self._solve(rule.body, {})):
                    head = subst(theta, rule.head)
                    if head not in self.facts:
                        self.facts[head] = (rule.name, theta, sup)
                        self.by_pred[head[0]].append(head)
                        new.append(head)
                        changed = True
        return new

    # ---- backward chaining ---------------------------------------------
    def _rename(self, rule):
        self._fresh += 1
        m = {}

        def rn(t):
            if is_var(t):
                m.setdefault(t, "%s_%d" % (t, self._fresh))
                return m[t]
            if isinstance(t, tuple):
                return tuple(rn(a) for a in t)
            return t
        return Rule(rule.name, rn(rule.head), [rn(b) for b in rule.body])

    def _bc(self, goal, theta, stack, depth):
        g = subst(theta, goal)
        pred = g[0]
        if pred in BUILTINS:
            for args in BUILTINS[pred](g[1:], self):
                t = unify(g, (pred,) + args, theta)
                if t is not None:
                    yield t, (fmt_atom((pred,) + args), "built-in", [])
            return
        self._steps -= 1
        ground = not occurs_var(g)
        if self._steps <= 0 or (ground and g in self._failed):
            return
        found = False
        for fact in [f for f in self.by_pred.get(pred, ()) if f in self.base]:
            t = unify(g, fact, theta)
            if t is not None:
                found = True
                yield t, (fmt_atom(fact), "%s fact" % self.facts[fact][0], [])
        if depth > 70 or g in stack:
            return
        for rule in self.rules:
            if rule.head[0] != pred:
                continue
            r = self._rename(rule)
            t = unify(r.head, g, theta)
            if t is None:
                continue
            for t2, kids in self._bc_all(r.body, t, stack | {g}, depth + 1):
                found = True
                yield t2, (fmt_atom(subst(t2, g)), rule.name, kids)
        if ground and not found:
            # Failure memo for this query: never retry a ground goal that failed.
            # Can only make the search incomplete, never unsound.
            self._failed.add(g)

    def _bc_all(self, body, theta, stack, depth):
        if not body:
            yield theta, []
            return
        for t1, n1 in self._bc(body[0], theta, stack, depth):
            for t2, rest in self._bc_all(body[1:], t1, stack, depth):
                yield t2, [n1] + rest

    def backward_chain(self, query):
        """Answer e.g. ('Safe', (3,4)) or ('Retrievable',); return (ok, proof_lines)."""
        self._failed, self._steps = set(), 20000
        for theta, tree in self._bc(query, {}, frozenset(), 0):
            lines = []

            def show(node, indent):
                atom, how, kids = node
                lines.append("%s%s   [%s]" % ("  " * indent, atom, how))
                for k in kids:
                    show(k, indent + 1)
            show(tree, 0)
            return True, lines
        return False, []


# ======================================================================
# Facade used by agent.py
# ======================================================================
class WorldKB:
    """Wraps PropKB (+ HornKB in Level 2) so the agent does one TELL per percept."""

    def __init__(self):
        self.prop = PropKB()
        for label, cls in static_clauses():
            self.prop.tell(cls, label)
        self.horn = HornKB()
        for c in (MP, (1, 2), (2, 1)):
            self.horn.tell_fact(("Safe", c), "background")
        self.horn.tell_fact(("Reachable", MP), "background")
        self.fc_new = []

    def tell_horn(self, percept):
        """TELL the first-order KB the percept facts, then forward-chain."""
        pos = percept["pos"]
        h = self.horn
        if percept["agent_alive"]:
            h.tell_fact(("Visited", pos))
        h.tell_fact(("Tremor" if percept["tremor"] else "NoTremor", pos))
        if percept["last_result"] == "FOUND_FILE":
            h.tell_fact(("PickedUp", pos))
        elif not percept["has_file"]:
            if percept["last_result"] != "START":
                h.tell_fact(("Searched", pos))
            h.tell_fact(({"STRONG": "Strong", "WEAK": "Weak"}.get(percept["signal"], "NoSignal"), pos))
        self.fc_new = h.forward_chain()
        return self.fc_new

    def tell_percept(self, percept):
        """TELL everything one percept says (propositional + first-order KB).
        Returns the told propositional clauses as text."""
        self.tell_horn(percept)
        pos = percept["pos"]
        told = []
        facts = []
        if percept["agent_alive"]:
            facts.append(("alive at %s" % (pos,), [[(sym("Mine", pos), False)]]))
        if percept["last_result"] == "FOUND_FILE":
            facts.append(("picked up file at %s" % (pos,), [[(sym("File", pos), True)]]))
        elif not percept["has_file"] and percept["last_result"] != "START":
            facts.append(("no file at %s" % (pos,), [[(sym("File", pos), False)]]))
        signal = None if percept["has_file"] else percept["signal"]
        for label, cls in facts + percept_clauses(pos, percept["tremor"], signal):
            self.prop.tell(cls, label)
            if label.startswith(("percept", "alive", "no file", "picked")):
                told.extend(clause_str(frozenset(c)) for c in cls)
        self._mine_cardinality()
        return told

    def _mine_cardinality(self):
        """At most MAX_MINES mines. The full CNF (every 6-subset of 64 cells) is
        far too big, so only the instances that can fire are told: once
        MAX_MINES mines are proven, (¬M_a ∨ ... ∨ ¬M_e ∨ ¬M_x) for every other x."""
        mines = sorted(self.mine_cells())
        if len(mines) != MAX_MINES:
            return
        base = [(sym("Mine", m), False) for m in mines]
        self.prop.tell([base + [(sym("Mine", c), False)] for c in ALL_CELLS if c not in mines],
                       "at most %d mines" % MAX_MINES)

    def safe_cells(self):
        return {c for c in ALL_CELLS if self.prop.known((sym("Mine", c), False))}

    def mine_cells(self):
        return {c for c in ALL_CELLS if self.prop.known((sym("Mine", c), True))}

    def file_candidates(self):
        return [c for c in ALL_CELLS if not self.prop.known((sym("File", c), False))]

    def ask_safe(self, cell):
        return self.prop.ask((sym("Mine", cell), False))

    def ask_mine(self, cell):
        return self.prop.ask((sym("Mine", cell), True))

    def ask_file(self, cell):
        return self.prop.ask((sym("File", cell), True))
