"""Check: the first feasible HLA must equal choose_subtask's choice, at every step of a game.
Usage (from the project folder):  python -m scripts.check_hla     (expected: 0 mismatches)"""
import argparse
from scripts import play_agents as pa
from src.agents.search import choose_subtask
from src.agents.hla import feasible_subtasks

for layout in ("cramped_room", "forced_coordination"):
    args = argparse.Namespace(layout=layout, team="search+search", algo0="astar", algo1="astar",
                              partner="recognize", convention=False, llm_model=None,
                              horizon=400, gif=None)
    team = pa.build_team(args)
    traj = pa.play(args, team)
    mdp = team.agents[0].mdp
    mismatches = 0
    for t, state in enumerate(traj["ep_states"][0]):
        for chef in (0, 1):
            first = feasible_subtasks(state, mdp, chef)[0].name
            original = choose_subtask(state, mdp, chef).name
            if first != original:
                mismatches += 1
                print(f"{layout} t={t} chef {chef}: feasible[0]={first}, choose_subtask={original}")
    print(f"{layout}: {mismatches} mismatches")