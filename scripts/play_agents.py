"""Play one Overcooked-AI game with two agents and report the result.

Step 2 of PLAN_GAME_SIDE.md. Template only: the options are defined, the functions are
empty on purpose and get filled in step by step.

Usage (from the project folder), once written:
    python scripts/play_agents.py
    python scripts/play_agents.py --layout forced_coordination --algo0 astar --algo1 bfs
    python scripts/play_agents.py --partner continue --horizon 300 --gif results/game.gif
"""

import argparse
import sys
from pathlib import Path

# Make the project root importable, so `from src.agents... import ...` works when this
# script is run as `python scripts/play_agents.py` from the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LAYOUTS = ["cramped_room", "forced_coordination"]
TEAMS = ["search+search", "search+llm", "llm+llm"]
ALGORITHM_NAMES = ["bfs", "dls", "ids", "astar", "greedy"]
PARTNER_MODEL_NAMES = ["stay", "continue"]


def parse_args():
    parser = argparse.ArgumentParser(description="Play one Overcooked-AI game with two agents.")
    parser.add_argument("--layout", default="cramped_room", choices=LAYOUTS)
    parser.add_argument("--team", default="search+search", choices=TEAMS,
                        help="who plays: two search agents, search + LLM, or two LLMs")
    parser.add_argument("--algo0", default="astar", choices=ALGORITHM_NAMES,
                        help="search algorithm of chef 0 (ignored if chef 0 is an LLM)")
    parser.add_argument("--algo1", default="astar", choices=ALGORITHM_NAMES,
                        help="search algorithm of chef 1 (ignored if chef 1 is an LLM)")
    parser.add_argument("--partner", default="stay", choices=PARTNER_MODEL_NAMES,
                        help="how each search agent predicts the other chef")
    parser.add_argument("--llm-model", default=None,
                        help="LLM model name (default: OPENAI_MODEL in .env); only for LLM teams")
    parser.add_argument("--horizon", type=int, default=200, help="time steps to play")
    parser.add_argument("--gif", default=None,
                        help="save the game as a GIF at this path (omit for no GIF)")
    return parser.parse_args()


def build_team(args):
    """Create the two agents for args.team and return them as an AgentPair."""
    # TODO (Step 2a): search+search with SearchAgent; LLM teams -> "not available yet".
    raise NotImplementedError("build_team is not written yet")


def play(args, team):
    """Play one game on args.layout for args.horizon steps; return the trajectories."""
    # TODO (Step 2b): OvercookedGridworld + OvercookedEnv + env.get_rollouts.
    raise NotImplementedError("play is not written yet")


def print_summary(args, trajectories):
    """Print what happened: score, soups, and per-chef search statistics from step_info."""
    # TODO (Step 2c): decide what to print.
    raise NotImplementedError("print_summary is not written yet")


def save_gif(args, trajectories):
    """Draw every state of the game and save it as an animated GIF at args.gif."""
    # TODO (Step 2d): StateVisualizer, as in scripts/watch_episode.py.
    raise NotImplementedError("save_gif is not written yet")


def main():
    args = parse_args()
    team = build_team(args)
    trajectories = play(args, team)
    print_summary(args, trajectories)
    if args.gif:
        save_gif(args, trajectories)


if __name__ == "__main__":
    main()
