"""
Mission replay UI for the demo.

    python demo.py            -> runs the agent, writes replay.html, opens it in the browser
    python demo.py --no-open  -> just write replay.html

Records three missions with the real agent: Map A, Map B, and a random map on
which no move can be proven safe at some point (to show a calculated risk).
The page is self-contained (no internet, no installs). The submitted trace.log
is not touched: demo traces go to a temporary folder.
"""
import json
import os
import random
import sys
import tempfile
import webbrowser

import agent
from sim import Sim

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "replay.html")
CELLS = [(r, c) for r in range(1, 9) for c in range(1, 9)]


def record(sim, title, subtitle):
    events = []
    agent.run(sim, recorder=events.append)
    steps = [e for e in events if e["type"] == "step"]
    notes = [e for e in events if e["type"] == "note"]
    risky = sum(1 for s in steps if any("calculated risk" in p for p in s["proof"]))
    return {
        "title": title, "subtitle": subtitle, "summary": sim.summary(),
        "truth": {"mines": sorted(sim._mines), "file": sim._file},
        "steps": steps, "notes": notes, "risky": risky,
    }


def find_risk_map(tmp):
    """Search random briefing-legal maps (logic only) for one where the agent
    must take a calculated risk and still extracts the file."""
    rng = random.Random(7)
    free = [c for c in CELLS if c not in {(1, 1), (1, 2), (2, 1)}]
    for i in range(400):
        mines = rng.sample(free, rng.randint(3, 5))
        f = rng.choice([c for c in CELLS if c not in mines and c != (1, 1)])
        path = os.path.join(tmp, "risk_%d" % i)
        os.makedirs(path)
        with open(path + ".json", "w") as fh:
            json.dump({"file": f, "mines": mines}, fh)
        sim = Sim(path + ".json", path, os.path.join(ROOT, "data"))
        events = []
        agent.run(sim, recorder=events.append)
        s = sim.summary()
        took_risk = any("calculated risk" in p for e in events if e["type"] == "step" for p in e["proof"])
        if took_risk and s["file_extracted"] and s["agent_alive"]:
            return Sim(path + ".json", path, os.path.join(ROOT, "data"))
    return None


def main():
    tmp = tempfile.mkdtemp()
    agent.TRACE_FILE = os.path.join(tmp, "trace.log")      # never overwrite the submitted trace
    missions = [
        record(Sim.practice("map_A"), "Map A", "Practice map, intel available"),
        record(Sim.practice("map_B"), "Map B", "Practice map, intel available (submitted trace.log)"),
    ]
    risk = find_risk_map(tmp)
    if risk:
        missions.append(record(risk, "Calculated risk",
                               "Random map, no intel: at one point no move can be proven safe"))
    data = json.dumps(missions, separators=(",", ":")).replace("</", "<\\/")
    with open(os.path.join(ROOT, "replay_template.html"), encoding="utf-8") as f:
        html = f.read().replace("__MISSIONS__", data)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    for i, m in enumerate(missions):
        s = m["summary"]
        risk_steps = [k for k, st in enumerate(m["steps"]) if any("calculated risk" in p for p in st["proof"])]
        print("%-16s extracted=%s alive=%s actions=%d risky_moves=%d%s" % (
            m["title"], s["file_extracted"], s["agent_alive"], s["actions_used"], m["risky"],
            "  (open replay.html#m=%d&s=%d)" % (i, risk_steps[0]) if risk_steps else ""))
    print("wrote", OUT)
    if "--no-open" not in sys.argv:
        webbrowser.open("file://" + OUT.replace("\\", "/"))


if __name__ == "__main__":
    main()
