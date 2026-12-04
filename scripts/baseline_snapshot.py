"""Snapshot of search+search behavior, to prove a refactor changes nothing.
Usage:  python -m scripts.baseline_snapshot save     (before the change)
        python -m scripts.baseline_snapshot compare  (after the change)"""
import argparse, json, sys
from overcooked_ai_py.mdp.actions import Action
from scripts import play_agents as pa

FILE = "results/baseline_snapshot.json"

def run_all():
    out = {}
    for layout in ("cramped_room", "forced_coordination"):
        for algo in ("bfs", "dls", "ids", "astar", "greedy"):
            args = argparse.Namespace(layout=layout, team="search+search", algo0=algo, algo1=algo,
                                      partner="recognize", convention=False, llm_model=None,
                                      horizon=200, gif=None)
            traj = pa.play(args, pa.build_team(args))
            infos = [step["agent_infos"] for step in traj["ep_infos"][0]]
            out[f"{layout}/{algo}"] = {
                "score": int(traj["ep_returns"][0]),
                "nodes": [sum(i[c]["nodes"] for i in infos) for c in (0, 1)],
                "actions": [[Action.to_char(a) for a in joint] for joint in traj["ep_actions"][0]],
            }
            print(f"{layout}/{algo}: score {out[f'{layout}/{algo}']['score']}")
    return out

if sys.argv[1] == "save":
    json.dump(run_all(), open(FILE, "w"))
    print("saved", FILE)
else:
    before, after = json.load(open(FILE)), run_all()
    same = all(before[k] == after[k] for k in before)
    for k in before:
        if before[k] != after[k]:
            print("DIFFERENT:", k)
    print("IDENTICAL" if same else "CHANGED")