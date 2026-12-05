# Play one Overcooked-AI game with two agents and report the result
# Usage
#   python scripts/play_agents.py
#   python scripts/play_agents.py --layout forced_coordination --algo0 astar --algo1 bfs
#   python scripts/play_agents.py --partner continue --horizon 300 --gif results/game.gif
#   python scripts/play_agents.py --team search+llm --horizon 30     # chef 1 = LLM (uses API key)

import argparse
import inspect
import os
import sys
from pathlib import Path
from overcooked_ai_py.agents.agent import AgentPair
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.search import ALGORITHMS, PARTNER_MODELS
from src.agents.search_agent import SearchAgent
from src.agents.partner_models import PlanRecognitionPartner
from src.llm.llm_partner import LLMPartner
from src.llm.llm_job_agent import LLMJobAgent, FirstFeasibleChooser

LAYOUTS = ["cramped_room", "forced_coordination"]
TEAMS = ["search+search", "search+llm", "llm+llm", "search+hybrid-test",
         "search+hybrid", "hybrid+hybrid"]
ALGORITHM_NAMES = ["bfs", "dls", "ids", "astar", "greedy"]
PARTNER_MODEL_NAMES = ["stay", "continue", "recognize"]


#Playing a game 
#Read the command-line options as described in scripts/explain_options.py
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


#New partner-model object for one search agent. each agent needs its own memory
#"recognize" needs the kitchen to know where the targets are
#"stay" and "continue" come from search.py
def make_partner_model(args):
    if args.partner == "recognize":
        return PlanRecognitionPartner(OvercookedGridworld.from_layout_name(args.layout))
    return PARTNER_MODELS[args.partner]()

#The GPT chooser for the hybrid chefs, from src/llm/job_chooser.py (Feride's part)
#It is pluggable: any class in that file with a method choose_subgoal(state, feasible) is used.
#Returns the class, or None if the file has no such class yet
def find_gpt_chooser():
    import src.llm.job_chooser as module
    for obj in vars(module).values():
        if (inspect.isclass(obj) and obj.__module__ == module.__name__
                and callable(getattr(obj, "choose_subgoal", None))):
            return obj
    return None

#A NEW chooser object for one hybrid chef (each chef keeps its own memory)
#The model name is passed if the chooser's constructor takes a `model` argument
def make_gpt_chooser(args):
    chooser_class = find_gpt_chooser()
    if chooser_class is None:
        raise SystemExit(f"Team '{args.team}' is not available yet: src/llm/job_chooser.py has "
                         f"no chooser class with choose_subgoal(state, feasible).")
    if "model" in inspect.signature(chooser_class).parameters:
        return chooser_class(model=args.llm_model)
    return chooser_class()

#Create the two chefs for args.team as an AgentPair (first agent = chef 0, second = chef 1)
#search+search: each search agent has its own algorithm (--algo0 / --algo1) and its own
#partner-model object, so their memories never mix
#search+llm:    chef 0 = search agent (--algo0), chef 1 = LLM
#llm+llm:       two LLM chefs
#search+hybrid: chef 0 = search agent, chef 1 = LLMJobAgent with the GPT chooser
#hybrid+hybrid: two LLMJobAgents, each with its own GPT chooser
def build_team(args):
    if args.team == "search+search":
        return AgentPair(SearchAgent(ALGORITHMS[args.algo0], make_partner_model(args),
                                     use_convention=args.convention),
                         SearchAgent(ALGORITHMS[args.algo1], make_partner_model(args),
                                     use_convention=args.convention))
    if args.team == "search+llm":
        return AgentPair(SearchAgent(ALGORITHMS[args.algo0], make_partner_model(args),
                                     use_convention=args.convention),
                         LLMPartner(args.llm_model))
    if args.team == "search+hybrid-test":
        return AgentPair(SearchAgent(ALGORITHMS[args.algo0], make_partner_model(args),
                                     use_convention=args.convention),
                         LLMJobAgent(ALGORITHMS[args.algo1], make_partner_model(args),
                                     FirstFeasibleChooser(),
                                     use_convention=args.convention))
    if args.team == "search+hybrid":
        return AgentPair(SearchAgent(ALGORITHMS[args.algo0], make_partner_model(args),
                                     use_convention=args.convention),
                         LLMJobAgent(ALGORITHMS[args.algo1], make_partner_model(args),
                                     make_gpt_chooser(args), use_convention=args.convention))
    if args.team == "hybrid+hybrid":
        return AgentPair(LLMJobAgent(ALGORITHMS[args.algo0], make_partner_model(args),
                                     make_gpt_chooser(args), use_convention=args.convention),
                         LLMJobAgent(ALGORITHMS[args.algo1], make_partner_model(args),
                                     make_gpt_chooser(args), use_convention=args.convention))
    return AgentPair(LLMPartner(args.llm_model), LLMPartner(args.llm_model))


#Play one game on args.layout for args.horizon steps and return the trajectories
def play(args, team):
    kitchen = OvercookedGridworld.from_layout_name(args.layout)
    env = OvercookedEnv.from_mdp(kitchen, horizon=args.horizon, info_level=0)
    return env.get_rollouts(team, num_games=1, info=False)

#Print one line per step. each chef's action and statistic, running score and final score
def print_summary(args, trajectories):
    score = 0
    kinds = args.team.split("+")
    stat = lambda info: f"{info.get('job', '?')}, {info['nodes']} nodes" if "nodes" in info else \
        (f"{info['tokens']} tokens" if info["tokens"] else "reused answer") + \
        (" (invalid answer)" if info["invalid"] else "")
    for t, (a0, a1) in enumerate(trajectories["ep_actions"][0]):
        infos = trajectories["ep_infos"][0][t]["agent_infos"]
        score += trajectories["ep_rewards"][0][t]
        print(f"Step {t:3d} | Chef 0 ({kinds[0]}) action: {Action.to_char(a0)}, {stat(infos[0])}"
              f" | Chef 1 ({kinds[1]}) action: {Action.to_char(a1)}, {stat(infos[1])}"
              f" | Score so far: {score}")
    print(f"\nFinal team score: {trajectories['ep_returns'][0]}")

#Draw every state of the game and save it as an animated GIF at args.gif 
#Used only with gif. pygame draws headless in memory
def save_gif(args, trajectories):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame
    from PIL import Image
    from overcooked_ai_py.visualization.state_visualizer import StateVisualizer

    states = trajectories["ep_states"][0]
    grid = OvercookedGridworld.from_layout_name(args.layout).terrain_mtx
    hud = StateVisualizer.default_hud_data_from_trajectories(trajectories)

    pygame.init()
    visualizer = StateVisualizer()
    frames = []
    for state, hud_data in zip(states, hud):
        surface = visualizer.render_state(state, grid=grid, hud_data=hud_data)
        raw = pygame.image.tostring(surface, "RGB")
        frames.append(Image.frombytes("RGB", surface.get_size(), raw))

    path = Path(args.gif)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=125, loop=0)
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