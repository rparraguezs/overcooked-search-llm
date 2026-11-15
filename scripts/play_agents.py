# Play one Overcooked-AI game with two agents and report the result
# Teams: search+search, search+llm (chef 1 = LLM), llm+llm. The LLM partner (LLMPartner) is defined here. it calls GPT only for the LLM teams
# Usage
#   python scripts/play_agents.py
#   python scripts/play_agents.py --layout forced_coordination --algo0 astar --algo1 bfs
#   python scripts/play_agents.py --partner continue --horizon 300 --gif results/game.gif
#   python scripts/play_agents.py --team search+llm --horizon 30     # chef 1 = LLM (uses API key)

import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from overcooked_ai_py.agents.agent import Agent, AgentPair
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.search import ALGORITHMS, PARTNER_MODELS
from src.agents.search_agent import SearchAgent
from src.agents.partner_models import PlanRecognitionPartner


LAYOUTS = ["cramped_room", "forced_coordination"]
TEAMS = ["search+search", "search+llm", "llm+llm"]
ALGORITHM_NAMES = ["bfs", "dls", "ids", "astar", "greedy"]
PARTNER_MODEL_NAMES = ["stay", "continue", "recognize"]

#LLM partner: state -> text prompt -> GPT -> action

#LLM actions
LLM_ACTIONS = {"up": Direction.NORTH, "down": Direction.SOUTH, "left": Direction.WEST,
               "right": Direction.EAST, "stay": Action.STAY, "interact": Action.INTERACT}

#Game rules sent to GPT before every question
LLM_RULES = """You are a chef in Overcooked, playing with a partner. Goal: deliver as many onion
soups as possible. Put 3 onions in a pot (P), interact with the pot to start cooking, wait until
the soup is ready, pick it up with a dish (D), and bring it to the serving window (S)
Map: X counter, O onion pile, ↑0 / ↑1 = chef 0 / chef 1 and the way they face.
A move goes one tile if it is floor, otherwise it only turns you. "interact" uses the tile
you face. You hold one item at a time. Two chefs cannot share a tile.
Answer with one word: up, down, left, right, stay or interact."""

# A chef that asks GPT for its action. Key and model come from .env
# Each step: the kitchen as text (mdp.state_string) + who it is + what each chef holds
# GPT is called only for a situation not seen before in this game. otherwise the saved answer is reused
# An answer that is not one of the six actions is played as stay and marked invalid
class LLMPartner(Agent):

    def __init__(self, model=None):
        super().__init__()
        load_dotenv()
        self.model = model or os.environ["OPENAI_MODEL"]
        self.client = OpenAI()
        self.answers = {}

    def reset(self):
        super().reset()
        self.answers = {}

    def action(self, state):
        held = [p.held_object.name if p.held_object else "nothing" for p in state.players]
        prompt = (f"{self.mdp.state_string(state)}\n"
                  f"You are chef {self.agent_index}. Chef 0 holds {held[0]}, chef 1 holds {held[1]}.\n"
                  f"Your next action?")
        tokens = 0
        if prompt not in self.answers:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": LLM_RULES},
                          {"role": "user", "content": prompt}])
            self.answers[prompt] = response.choices[0].message.content.strip().strip('."').lower()
            tokens = response.usage.total_tokens
        word = self.answers[prompt]
        info = {"tokens": tokens, "invalid": word not in LLM_ACTIONS}
        return LLM_ACTIONS.get(word, Action.STAY), info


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

#Create the two chefs for args.team as an AgentPair (first agent = chef 0, second = chef 1)
#search+search: each search agent has its own algorithm (--algo0 / --algo1) and its own
#partner-model object, so their memories never mix
#search+llm:    chef 0 = search agent (--algo0), chef 1 = LLM
#llm+llm:       two LLM chefs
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
    stat = lambda info: f"{info['nodes']} nodes" if "nodes" in info else \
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