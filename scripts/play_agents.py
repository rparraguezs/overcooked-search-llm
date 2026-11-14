"""Play one Overcooked-AI game with two agents and report the result.

Step 2 of PLAN_GAME_SIDE.md. Template only: the options are defined, the functions are
empty on purpose and get filled in step by step.

Usage (from the project folder), once written:
    python scripts/play_agents.py
    python scripts/play_agents.py --layout forced_coordination --algo0 astar --algo1 bfs
    python scripts/play_agents.py --partner continue --horizon 300 --gif results/game.gif
"""

import argparse
import os
import sys
from pathlib import Path

# 1. Tell Python where the project root is (so `src` can be found)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 2. Headless pygame (before importing pygame)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

# 3. Libraries
import pygame
from PIL import Image
from overcooked_ai_py.agents.agent import AgentPair
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer

# 4. Our code (needs step 1 first)
from src.agents.search import ALGORITHMS, PARTNER_MODELS
from src.agents.search_agent import SearchAgent
from src.agents.partner_models import PlanRecognitionPartner

LAYOUTS = ["cramped_room", "forced_coordination"]
TEAMS = ["search+search", "search+llm", "llm+llm"]
ALGORITHM_NAMES = ["bfs", "dls", "ids", "astar", "greedy"]
PARTNER_MODEL_NAMES = ["stay", "continue", "recognize"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Play one Overcooked-AI game with two agents.",
        epilog="Full explanation of every option: python scripts/explain_options.py [option]")
    parser.add_argument("--layout", default="cramped_room", choices=LAYOUTS)
    parser.add_argument("--team", default="search+search", choices=TEAMS,
                        help="who plays: two search agents, search + LLM, or two LLMs")
    parser.add_argument("--algo0", default="astar", choices=ALGORITHM_NAMES,
                        help="search algorithm of chef 0 (ignored if chef 0 is an LLM)")
    parser.add_argument("--algo1", default="astar", choices=ALGORITHM_NAMES,
                        help="search algorithm of chef 1 (ignored if chef 1 is an LLM)")
    parser.add_argument("--partner", default="stay", choices=PARTNER_MODEL_NAMES,
                        help="how each search agent predicts the other chef "
                             "(recognize = plan recognition, AIMA 18.1.4)")
    parser.add_argument("--convention", action="store_true",
                        help="apply the convention 'lowest index wins ties' inside each search")
    parser.add_argument("--llm-model", default=None,
                        help="LLM model name (default: OPENAI_MODEL in .env); only for LLM teams")
    parser.add_argument("--horizon", type=int, default=200, help="time steps to play")
    parser.add_argument("--gif", default=None,
                        help="save the game as a GIF at this path (omit for no GIF)")
    return parser.parse_args()


def make_partner_model(args):
    """A NEW partner-model object for one agent (each agent needs its own memory)."""
    if args.partner == "recognize":
        # Plan recognition needs the kitchen to know where the targets are.
        return PlanRecognitionPartner(OvercookedGridworld.from_layout_name(args.layout))
    return PARTNER_MODELS[args.partner]()        # Feride's models: "stay", "continue"


def build_team(args):
    """Create the two agents for args.team and return them as an AgentPair."""
    # Two search agents: each gets its own algorithm (by name from --algo0 / --algo1)
    # and its OWN partner-model object (the () creates a new one), so their memories
    # never mix.
    if args.team == "search+search":
        pair = AgentPair(SearchAgent(ALGORITHMS[args.algo0], make_partner_model(args),
                                     use_convention=args.convention),
                         SearchAgent(ALGORITHMS[args.algo1], make_partner_model(args),
                                     use_convention=args.convention))
        # AgentPair assigns chef numbers in order: first agent = chef 0, second = chef 1.
        return pair
    # search+llm and llm+llm need LLM agent, which doesn't exist yet.
    raise SystemExit(f"Team '{args.team}' is not available yet: it needs LLM agent.")

def play(args, team):
    """Play one game on args.layout for args.horizon steps; return the trajectories."""
    # The kitchen: map + rules for the chosen layout (also the simulator agents search with).
    kitchen = OvercookedGridworld.from_layout_name(args.layout)
    # The game: creates the start state and lasts args.horizon steps; info_level=0 = no logs.
    env = OvercookedEnv.from_mdp(kitchen, horizon=args.horizon, info_level=0)
    # Play one full game: before it starts, Overcooked gives each agent its index and the
    # kitchen and calls reset(); then each step it calls both agents' action(state) and
    # applies the joint action. Returns everything that happened (states, rewards, step_info).
    return env.get_rollouts(team, num_games=1, info=False)


def print_summary(args, trajectories):
    """Print what happened: score, soups, and per-chef search statistics from step_info."""
    score = 0
    kinds = args.team.split("+") 
    for t, (a0, a1) in enumerate(trajectories["ep_actions"][0]):
        infos = trajectories["ep_infos"][0][t]["agent_infos"]
        score += trajectories["ep_rewards"][0][t]
        print(f"Step {t:3d} | Chef 0 ({kinds[0]}) action: {Action.to_char(a0)}, {infos[0]['nodes']} nodes"
              f" | Chef 1 ({kinds[1]}) action: {Action.to_char(a1)}, {infos[1]['nodes']} nodes"
              f" | Score so far: {score}")
    print(f"\nFinal team score: {trajectories['ep_returns'][0]}")                  
    


def save_gif(args, trajectories):
    """Draw every state of the game and save it as an animated GIF at args.gif."""
    states = trajectories["ep_states"][0]                                     # every state of game 0
    grid = OvercookedGridworld.from_layout_name(args.layout).terrain_mtx      # the kitchen map
    hud = StateVisualizer.default_hud_data_from_trajectories(trajectories)    # top bar: score, orders, step

    pygame.init()
    visualizer = StateVisualizer()
    frames = []
    for state, hud_data in zip(states, hud):
        surface = visualizer.render_state(state, grid=grid, hud_data=hud_data)    # draw one frame
        raw = pygame.image.tostring(surface, "RGB")
        frames.append(Image.frombytes("RGB", surface.get_size(), raw))           # pygame -> PIL image

    path = Path(args.gif)
    path.parent.mkdir(parents=True, exist_ok=True)                            # create results/ if missing
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=125, loop=0)   # 8 frames/s
    print(f"GIF saved: {path}")


def main():
    args = parse_args()
    team = build_team(args)
    trajectories = play(args, team)
    print_summary(args, trajectories)
    if args.gif:
        save_gif(args, trajectories)


if __name__ == "__main__":
    main()
