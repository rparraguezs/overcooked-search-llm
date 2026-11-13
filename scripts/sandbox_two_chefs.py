"""Sandbox: two chefs cooperate, BOTH driven by Feride's search code.

A learning mock, not the project's agent (the project pairs a search agent with an LLM).
Each time step, for each chef independently:
  1. choose_subtask() picks that chef's next job,
  2. the chef's search algorithm plans a path for the job, predicting the OTHER chef's
     moves with one of Feride's partner models ("stay" or "continue"),
  3. the chef keeps only the first move of its plan.
Both first moves form the joint action that Overcooked actually executes. Then both replan.

Usage (from the project folder):
    python scripts/sandbox_two_chefs.py                                   # Cramped Room, A* + A*
    python scripts/sandbox_two_chefs.py --layout forced_coordination
    python scripts/sandbox_two_chefs.py --algo0 astar --algo1 greedy --partner continue
Algorithms: bfs, dls, ids, astar, greedy     Partner models: stay, continue
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `src` and `scripts` importable
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from overcooked_ai_py.mdp.actions import Action  # noqa: E402
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld  # noqa: E402

from src.agents.search import ALGORITHMS, PARTNER_MODELS, choose_subtask  # noqa: E402
from scripts.sandbox_solo_chef import save_gif  # noqa: E402

NAMES = {(0, -1): "N", (0, 1): "S", (1, 0): "E", (-1, 0): "W", (0, 0): "STAY", "interact": "INT"}


def plan_first_move(state, kitchen, me, search, partner_model, max_nodes, depth_limit):
    """One chef's decision: (first move, job name, plan length, nodes expanded)."""
    job = choose_subtask(state, kitchen, me)
    if job.name == "wait":
        return Action.STAY, job.name, 0, 0
    other = 1 - me
    root_t = state.timestep

    def successors(s):
        # Feride's partner models need the depth; each state carries its timestep,
        # so depth = how many steps this imagined state is ahead of the real one.
        partner_move = partner_model.predict(s, other, s.timestep - root_t)
        for a in Action.ALL_ACTIONS:
            joint = (a, partner_move) if me == 0 else (partner_move, a)
            nxt, info = kitchen.get_state_transition(s, joint)
            yield a, nxt, sum(info["sparse_reward_by_agent"])   # shared team reward

    result = search(state, successors, job.is_goal, heuristic=job.heuristic,
                    max_nodes=max_nodes, depthLimit=depth_limit)
    move = result.plan[0] if result.found and result.plan else Action.STAY
    return move, job.name, len(result.plan or []), result.nodeExpanded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", default="cramped_room", help="cramped_room or forced_coordination")
    parser.add_argument("--algo0", default="astar", choices=sorted(ALGORITHMS), help="chef 0's algorithm")
    parser.add_argument("--algo1", default="astar", choices=sorted(ALGORITHMS), help="chef 1's algorithm")
    parser.add_argument("--partner", default="stay", choices=sorted(PARTNER_MODELS),
                        help="how each chef predicts the other inside its search")
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--depth-limit", type=int, default=25)
    parser.add_argument("--gif", default=None, help="default results/duo_<layout>_<algo0>_<algo1>.gif")
    parser.add_argument("--quiet", action="store_true", help="only print the summary")
    args = parser.parse_args()

    kitchen = OvercookedGridworld.from_layout_name(args.layout)
    state = kitchen.get_standard_start_state()
    searches = [ALGORITHMS[args.algo0], ALGORITHMS[args.algo1]]
    models = [PARTNER_MODELS[args.partner](), PARTNER_MODELS[args.partner]()]   # model[i] = chef i's view of the other
    print(f"Layout: {args.layout}   chef0: {args.algo0}   chef1: {args.algo1}   partner model: {args.partner}")
    print(kitchen.state_string(state))

    states, score = [state], 0
    delivered = [0, 0]
    nodes = [0, 0]
    last_jobs = [None, None]
    t0 = time.perf_counter()
    for step in range(args.horizon):
        for me in (0, 1):
            models[me].observe(state, 1 - me)          # update the prediction from the real game
        decisions = [plan_first_move(state, kitchen, me, searches[me], models[me],
                                     args.max_nodes, args.depth_limit) for me in (0, 1)]
        joint = (decisions[0][0], decisions[1][0])
        state, info = kitchen.get_state_transition(state, joint)
        rewards = info["sparse_reward_by_agent"]
        score += sum(rewards)
        states.append(state)
        for me in (0, 1):
            nodes[me] += decisions[me][3]
            delivered[me] += rewards[me] // 20
        jobs = [d[1] for d in decisions]
        if not args.quiet and (jobs != last_jobs or sum(rewards)):
            note = "  +20 soup delivered!" if sum(rewards) else ""
            print(f"step {step:3d}  chef0: {jobs[0]:16s} {NAMES[joint[0]]:4s} | "
                  f"chef1: {jobs[1]:16s} {NAMES[joint[1]]:4s}{note}")
        last_jobs = jobs
    seconds = time.perf_counter() - t0

    print(f"\nTeam score: {score}  ({score // 20} soups in {args.horizon} steps)")
    print(f"Soups delivered by chef0: {delivered[0]}   by chef1: {delivered[1]}")
    print(f"Nodes expanded  chef0: {nodes[0]}   chef1: {nodes[1]}   planning time: {seconds:.2f} s")

    gif = Path(args.gif or f"results/duo_{args.layout}_{args.algo0}_{args.algo1}.gif")
    save_gif(states, kitchen, gif)
    print(f"GIF saved: {gif}")


if __name__ == "__main__":
    main()
