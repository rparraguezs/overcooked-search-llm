"""Sandbox: one chef plays alone in a 5x5 kitchen using Feride's search code.

This is a learning mock, not the project's agent. Each time step it:
  1. asks choose_subtask() for the chef's next job (get onion, start cooking, ...),
  2. runs the chosen search algorithm to plan a path for that job,
  3. executes only the FIRST move of the plan, then replans next step.

The second chef ('2' on the map) is parked and always stays, because Feride's
job chooser expects two players. It stands where it blocks nothing.

Usage (from the project folder):
    python scripts/sandbox_solo_chef.py                     # A*, 150 steps
    python scripts/sandbox_solo_chef.py --algo bfs
    python scripts/sandbox_solo_chef.py --algo greedy --gif results/solo_greedy.gif
Algorithms: bfs, dls, ids, astar, greedy
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `src` importable
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from overcooked_ai_py.mdp.actions import Action  # noqa: E402
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld  # noqa: E402

from src.agents.search import ALGORITHMS, choose_subtask  # noqa: E402

# 5x5 kitchen. X counter, O onions, P pot, D dishes, S serving window,
# 1 our chef, 2 parked partner (blocks no access tile and no path).
ROOM_5X5 = [
    "XXPXX",
    "O   O",
    "X  2X",
    "X1  X",
    "XDXSX",
]
OUR_CHEF, PARKED = 0, 1


def plan_first_move(state, kitchen, search, max_nodes, depth_limit):
    """Pick a job, search a plan for it, return (first move, job name, plan length, nodes)."""
    job = choose_subtask(state, kitchen, OUR_CHEF)
    if job.name == "wait":
        return Action.STAY, job.name, 0, 0

    def successors(s):
        for a in Action.ALL_ACTIONS:
            nxt, info = kitchen.get_state_transition(s, (a, Action.STAY))   # partner stays
            yield a, nxt, sum(info["sparse_reward_by_agent"])

    result = search(state, successors, job.is_goal, heuristic=job.heuristic,
                    max_nodes=max_nodes, depthLimit=depth_limit)
    move = result.plan[0] if result.found and result.plan else Action.STAY
    return move, job.name, len(result.plan or []), result.nodeExpanded


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", default="astar", choices=sorted(ALGORITHMS))
    parser.add_argument("--horizon", type=int, default=150, help="time steps to play")
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--depth-limit", type=int, default=25)
    parser.add_argument("--gif", default=None, help="save the game as a GIF (default results/solo_<algo>.gif)")
    parser.add_argument("--quiet", action="store_true", help="only print the summary")
    args = parser.parse_args()

    kitchen = OvercookedGridworld.from_grid(ROOM_5X5)
    state = kitchen.get_standard_start_state()
    search = ALGORITHMS[args.algo]
    print(f"Algorithm: {args.algo}   horizon: {args.horizon}")
    print(kitchen.state_string(state))

    states, score, total_nodes, last_job = [state], 0, 0, None
    t0 = time.perf_counter()
    for step in range(args.horizon):
        move, job, plan_len, nodes = plan_first_move(state, kitchen, search, args.max_nodes, args.depth_limit)
        total_nodes += nodes
        state, info = kitchen.get_state_transition(state, (move, Action.STAY))
        reward = sum(info["sparse_reward_by_agent"])
        score += reward
        states.append(state)
        if not args.quiet and (job != last_job or reward):
            note = f"  +{reward} soup delivered!" if reward else ""
            print(f"step {step:3d}  job={job:16s} plan={plan_len:2d} moves  nodes={nodes:4d}{note}")
        last_job = job
    seconds = time.perf_counter() - t0

    print(f"\nScore: {score}  ({score // 20} soups in {args.horizon} steps)")
    print(f"Nodes expanded: {total_nodes}   planning time: {seconds:.2f} s")

    gif = Path(args.gif or f"results/solo_{args.algo}.gif")
    save_gif(states, kitchen, gif)
    print(f"GIF saved: {gif}")


def save_gif(states, kitchen, path, fps=8):
    import pygame
    from PIL import Image
    from overcooked_ai_py.visualization.state_visualizer import StateVisualizer

    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.init()
    vis = StateVisualizer()
    frames = []
    for s in states:
        surf = vis.render_state(s, grid=kitchen.terrain_mtx,
                                hud_data=StateVisualizer.default_hud_data(s))
        frames.append(Image.frombytes("RGB", surf.get_size(), pygame.image.tostring(surf, "RGB")))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)


if __name__ == "__main__":
    main()
