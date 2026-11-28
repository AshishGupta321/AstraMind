# Operation Dead Drop: agent

This agent finds the classified file in a mined 8×8 sector and brings it back to the Mission Point. It works from logic it can prove, with ML-scored intel used to decide where to look first.

## Team roles

| Member | Role |
|---|---|
| Arpita | Logic pair: Level 1 propositional KB and resolution |
| Bhakti | Logic pair: Level 2 Horn rules, unification, chaining |
| Aryamann | ML pair: intel classifier, ROC, threshold |
| Ashish | ML pair: regression, clustering, belief map |

## How to run

You need Python 3 with numpy, pandas, scikit-learn and matplotlib.

```
python run_practice.py map_A          # play a practice map, then draw the sector
python run_practice.py map_B --trace  # also print every action
python intel.py                       # ML metrics, MLP comparison, roc_curve.png, belief_map.png
python demo.py                        # mission replay UI: writes replay.html and opens it
```

**Mission replay (`demo.py` → `replay.html`).** This runs the real agent on Map A, Map B and a random map where no move can be proven safe, then writes a self-contained page that works offline in any browser. For every step it shows:
- the grid as the agent knows it: proven-safe cells, proven mines, remaining file candidates and the path
- the percept, the decision, and both proofs (backward chaining and resolution)
- the showcase proofs when they happen
- toggles for the belief map and for revealing the true map (which the agent never sees)

Use ← → to step and the space bar to play. Deep links such as `replay.html#m=2&s=3` jump straight to the calculated-risk move. The demo writes its traces to a temporary folder, so the submitted `trace.log` is never touched. `run(sim)` takes an optional `recorder` argument for this; the scorer's plain `run(sim)` call is unchanged.

Every run writes `trace.log` next to `agent.py`. The submitted `trace.log` is from Map B. Models are trained when the agent starts, which takes well under a second, so no saved model files are needed. If the intel files or scikit-learn are missing, the agent logs that and carries on with logic alone.

| File | Contents |
|---|---|
| `agent.py` | `run(sim)`: main loop, BFS planner, target choice, risk decision, trace writer |
| `logic.py` | Level 1 propositional KB with resolution; Level 2 Horn KB with unification and forward/backward chaining |
| `intel.py` | Classifier, cost-based threshold, regression, clustering, belief map; offline report |
| `ml_report.md`, `roc_curve.png` | ML report, including the bonus MLP comparison |
| `belief_map.png` | Bonus: pre-mission belief map for Maps A and B (also written as text into `trace.log`) |
| `demo.py`, `replay_template.html`, `replay.html` | Mission replay UI for the demo |
| `tests/` | pytest suite (see Testing below) |
| `sim.py`, `run_practice.py`, `data/`, `maps/` | Organisers' kit, unchanged |

## Testing

```
pip install pytest
python -m pytest -q          # 83 tests, about 35 s
```

| File | What it checks |
|---|---|
| `test_percepts.py` | Each percept becomes the right CNF: the tremor biconditional, STRONG/WEAK/NONE rings, and no signal rules while carrying the file |
| `test_knowledge_base.py` | TELL and the unit closure, duplicate handling, contradiction detection, MP clear, exactly one file, no cell holds both, at most 5 mines |
| `test_inference.py` | ASK proofs, the set-of-support case `(A∨B) ∧ (A∨¬B) ⊨ A`, two readings pinning the file, and KB soundness against the truth on 25 random maps |
| `test_unification.py` | Bindings, shared variables, variable chains, occurs check, failure propagation |
| `test_forward_chaining.py` | Safe, Eliminated, Mine, recursive Reachable and FileAt derivations; fixpoint; agreement with the propositional KB |
| `test_backward_chaining.py` | Proof trees for `Safe(x)?` and `Retrievable?`; termination on a large disconnected region |
| `test_bfs.py` | Shortest paths, staying inside allowed cells, unreachable goals |
| `test_classifier.py` | Features, AUC > 0.8, coefficient signs, cost-minimising threshold, regression fit and inversion, trilateration and clustering on both maps, belief updates |
| `test_integration.py` | Intel to agent to trace.log: every required section, every move proved or flagged as a risk, contradicted intel dropped, logic-only fallback |
| `test_mission.py` | Maps A and B cleared with zero risky moves (Map A in the minimum 15 actions); 40 random maps with no unflagged deaths and inside the 30 s limit |

The suite writes traces to temporary folders and fails if it ever changes the submitted `trace.log`.

## Environment description

**PEAS**

| | |
|---|---|
| **Performance measure** | File extracted at MP (+25). Agent alive at the end (+8). Efficiency, 7 × actions left ÷ 100 if extracted. Costs: mine −50, file not retrieved −30, each wasted action −1. |
| **Environment** | 8×8 grid with 3 to 5 hidden mines and 1 hidden file. MP is (1,1); MP, (1,2) and (2,1) are always clear. There is a 100-action budget and a pre-mission intel pack that is often wrong. |
| **Actuators** | `MOVE N/E/S/W` and `EXTRACT` (only at MP while carrying the file). |
| **Sensors** | `tremor`: a mine is in one of the 4 neighbouring cells. `signal`: STRONG (file 1 away), WEAK (2 away) or NONE. Also position, `has_file`, `last_result` and actions left. |

**Properties**

| Property | Value | Why |
|---|---|---|
| Observable | **Partially** | The agent senses only its own cell's tremor and signal. Mines and the file are hidden. |
| Deterministic | **Deterministic** | Each action has exactly one outcome and sensors are noise-free. Only the intel pack is unreliable. |
| Static | **Static** | Mines and the file never move. Nothing changes while the agent decides. |
| Discrete | **Discrete** | Finite cells, four moves, and symbolic percepts. |
| Episodic / sequential | Sequential | Every move changes what can be sensed and proved later. |
| Agents | Single agent | |

## Design

**The golden rule.** The agent enters a cell only once the KB has proved it safe. Each move's proof is written to `trace.log`. The only exception is when no cell can be proven safe; see "Calculated risk" below.

**Level 1: propositional logic (`PropKB` in `logic.py`)**
- **Symbols** per cell: `Mine_r_c`, `File_r_c`, `Tremor_r_c`, `Strong_r_c`, `Weak_r_c`, `NoSig_r_c`.
- **Rules,** written in CNF when a cell is visited:
  - `Tremor_p ⇔ ∨ Mine_n` over the cell's neighbours.
  - `Strong_p ⇔` the file is exactly 1 away, and it is not in any other cell.
  - `Weak_p` is the same at distance 2.
  - `NoSig_p ⇔` no file within 2.
- **Background rules:** MP and its neighbours hold no mine; no cell holds both; exactly one file (at least one, plus at most one for each pair of cells); at most 5 mines.
- **TELL** keeps a unit-resolution closure up to date, so every derived literal records the clause and literals it came from.
- **ASK** is resolution refutation. It checks the closure first, then runs a bounded set-of-support search. The trace includes two full refutations that use only the clauses each derivation needed: the file pinned to (8,1) from the readings, and a mine at (5,2).

**Level 2: first-order Horn rules (`HornKB` in `logic.py`)**
- **13 definite clauses,** including:
  - `Safe(x) ⇐ Visited(y) ∧ NoTremor(y) ∧ Adjacent(x,y)`
  - `Eliminated(x) ⇐ Visited(y) ∧ NoSignal(y) ∧ Within2(x,y)`
  - `Mine(x) ⇐ Visited(y) ∧ Tremor(y) ∧ OnlyUnsafeNeighbour(x,y)`
  - `Reachable(x) ⇐ Safe(x) ∧ Adjacent(x,y) ∧ Reachable(y)`
  - `Retrievable ⇐ FileAt(x) ∧ Reachable(x)`
- **Unification** is written from scratch, with substitutions and an occurs check.
- **Forward chaining** runs to a fixpoint after every percept.
- **Backward chaining** renames variables apart before each rule use, checks for loops and remembers failed goals. It returns proof trees for `Safe(x)?` before every move and `Retrievable?` once the file is located.
- **Built-in predicates.** Grid geometry is computed by built-in predicates, and `OnlyUnsafeNeighbour`, `OnlyCandidate`, `AllMinesFound` and `NotMine` read facts that have already been derived.
- **Agreement check.** On both practice maps, forward chaining derives the same safe cells and mines as the propositional KB.

**Planning (`agent.py`)**
- BFS only ever routes through proven-safe cells.
- The next target is the proven-safe cell with the lowest cost: steps to reach it, plus expected steps from it to the file under the belief map, minus a bonus for the share of file candidates its reading is expected to rule out.
- Once the file is held, BFS routes home through proven-safe cells. Visited cells are a subset of these, so the route is equally provable and never longer.

**ML merged with the KB.** See `ml_report.md`. Intel is kept in a belief map that is never told to the KB. Reports contradicted by sensors are dropped.

**Calculated risk.** Used only when no cell can be proven safe.
- The agent picks the reachable unproven cell with the lowest estimated P(mine). That estimate comes from a tremor constraint shared out in proportion to the belief-map priors, or from the prior alone when no tremor constraint applies.
- It steps in only if P(mine) < 0.6. Holding still costs 30 for certain, and stepping in costs 50 with probability P(mine), so the risk is worth it while 50p < 30.
- The trace marks the move `UNPROVEN cell entered as a calculated risk` and gives the probability.

## Results

| | Outcome | Actions | Risky moves |
|---|---|---|---|
| Map A | Extracted, alive | 15 (shortest possible) | 0 |
| Map B | Extracted, alive | 31 | 0 |
| 200 random maps with generated intel | 197 extracted, 3 destroyed | 23.4 on average | Needed on 30 maps |

The slowest map took about 4 s, against the 30 s limit.

## Assumptions

- "MP is always clear" is read as no mine at MP. The file is assumed never to start at MP; the agent makes no claim about MP at the START percept.
- The "at most 5 mines" rule is told only for the instances that can fire, once 5 mines are proven. Writing it out in full would need millions of clauses. The "at least 3 mines" half is not encoded.
- `intel_truth` in the map JSON files is used only to evaluate the ML. The agent never reads it.
