# The LLM partner: an Overcooked chef whose moves are chosen by GPT
# state -> text prompt -> GPT -> action
# Used by scripts/play_agents.py for the teams search+llm and llm+llm

import os
from dotenv import load_dotenv
from openai import OpenAI
from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action, Direction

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

#A chef that asks GPT for its action.# A chef that asks GPT for its action. Key and model are read from .env (a placeholder key is enough for the fake-GPT test)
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