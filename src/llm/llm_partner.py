#The LLM partner: an Overcooked chef whose moves are chosen by GPT
#state -> text prompt -> GPT -> action
#Used by scripts/play_agents.py for the teams search+llm and llm+llm

import os
from collections import deque
from dotenv import load_dotenv
from openai import OpenAI
from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action, Direction

#LLM actions
LLM_ACTIONS = {"up": Direction.NORTH, "down": Direction.SOUTH, "left": Direction.WEST,
               "right": Direction.EAST, "stay": Action.STAY, "interact": Action.INTERACT}
#Position change -> move name, to infer the partner's move between two steps
MOVE_NAMES = {Direction.NORTH: "up", Direction.SOUTH: "down", Direction.WEST: "left",
              Direction.EAST: "right", (0, 0): "stay"}
MEMORY = 3          #how many recent actions/moves the chef remembers

#Role line per layout, per chef index (added to the user prompt; layouts not listed get none)
ROLES = {
    "forced_coordination": {
        0: "You can reach the pots and serving window but NOT the onions or dishes; "
           "take items your partner leaves on the counter.",
        1: "You can reach the onions (O) and dishes (D) but NOT the pots. Your job: take an onion "
           "from the onion pile (O), place it on the middle counter (X) for your partner, and repeat. "
           "Placing your onion ON the middle counter is your main job. "
           "Only picking items UP from the middle counter is forbidden. "
           "When a soup is cooking, bring a dish to the middle counter."},
    "cramped_room": {0: "Both chefs can reach everything.", 1: "Both chefs can reach everything."},
}

#Game rules sent to GPT before every question
LLM_RULES = """You are a chef in Overcooked, playing with a partner. Goal: deliver as many onion
soups as possible. Put 3 onions in a pot (P), interact with the pot to start cooking, wait until
the soup is ready, pick it up with a dish (D), and bring it to the serving window (S)
Map: X counter, O onion pile, ↑0 / ↑1 = chef 0 / chef 1 and the way they face.
A move goes one tile if it is floor, otherwise it only turns you. "interact" uses the tile
you face. You hold one item at a time. Two chefs cannot share a tile.
You can place the item you hold on a counter (X) with interact, and pick up items
from counters. Use counters to pass items to your partner.
Use your recent actions: if an action had no effect, do something different.
Answer with one word: up, down, left, right, stay or interact."""


TILE_NAMES = {"X": "counter (X)", "P": "pot (P)", "O": "onion pile (O)", "D": "dish pile (D)",
              "S": "serving window (S)", " ": "floor"}


def _facing_text(mdp, state, me):
    """'You are facing: <tile> (<what is on it, or empty>).' for the tile in front of chef `me`."""
    player = state.players[me]
    pos = Action.move_in_direction(player.position, player.orientation)
    tile = TILE_NAMES.get(mdp.get_terrain_type_at_pos(pos), "unknown tile")
    if state.has_object(pos):
        obj = state.get_object(pos)
        if obj.name == "soup":
            status = "ready" if obj.is_ready else "cooking" if obj.is_cooking else "not cooking"
            what = f"soup with {len(obj.ingredients)} onion(s), {status}"
        else:
            what = obj.name
    elif any(p.position == pos for p in state.players):
        what = "your partner"
    else:
        what = "empty"
    return f"You are facing: {tile} ({what}).\n"


def _snapshot(player):
    """What a chef's action can change about the chef itself: tile, facing, held item."""
    held = player.held_object.to_dict() if player.held_object else None
    return player.position, player.orientation, held


#A chef that asks GPT for its action. Key and model are read from .env (a placeholder key is enough for the fake-GPT test)
#Model-based reflex agent (AIMA 2.4): besides the current state it keeps a short memory
#(its last actions, the partner's last moves, the previous state) and puts it in the prompt
#Each step: the kitchen as text (mdp.state_string) + who it is + what each chef holds + memory
#GPT is called only for a prompt not seen before in this game, otherwise the saved answer is reused
#(the memory is part of the prompt, so a changed memory means a new question to GPT)
#An answer that is not one of the six actions is played as stay and marked invalid
class LLMPartner(Agent):

    def __init__(self, model=None):
        super().__init__()
        load_dotenv()
        self.model = model or os.environ["OPENAI_MODEL"]
        self.client = OpenAI()
        self.answers = {}
        self._clear_memory()

    def _clear_memory(self):
        self.my_actions = deque(maxlen=MEMORY)       #this chef's last actions, oldest first
        self.partner_moves = deque(maxlen=MEMORY)    #partner's last moves, oldest first
        self.prev_state = None
        self.stuck_steps = 0                         #consecutive steps our action had no effect

    def reset(self):
        super().reset()
        self.answers = {}
        self._clear_memory()

    def _update_memory(self, state):
        """Compare previous and current state; count consecutive steps our action had no effect."""
        if self.prev_state is None:
            return
        me, partner = self.agent_index, 1 - self.agent_index
        before, after = self.prev_state.players[partner].position, state.players[partner].position
        delta = (after[0] - before[0], after[1] - before[1])
        self.partner_moves.append(MOVE_NAMES.get(delta, "stay"))
        no_effect = (_snapshot(self.prev_state.players[me]) == _snapshot(state.players[me])
                     and self.prev_state.objects == state.objects   #pots, counters: a working interact changes these
                     and self.my_actions[-1] != "stay")             #staying is meant to change nothing
        self.stuck_steps = self.stuck_steps + 1 if no_effect else 0

    def _memory_text(self):
        lines = []
        if self.my_actions:
            lines.append(f"Your last actions: {', '.join(self.my_actions)}.")
        if self.stuck_steps:
            n = self.stuck_steps
            lines.append(f"Your last action had NO effect for {n} step{'s' if n > 1 else ''}: "
                         f"try something different.")
        if self.partner_moves:
            lines.append(f"Your partner's last moves: {', '.join(self.partner_moves)}.")
        return "".join(line + "\n" for line in lines)

    def action(self, state):
        self._update_memory(state)
        held = [p.held_object.name if p.held_object else "nothing" for p in state.players]
        role = ROLES.get(self.mdp.layout_name, {}).get(self.agent_index)
        role_line = f"{role}\n" if role else ""
        prompt = (f"{self.mdp.state_string(state)}\n"
                  f"You are chef {self.agent_index}. Chef 0 holds {held[0]}, chef 1 holds {held[1]}.\n"
                  f"{_facing_text(self.mdp, state, self.agent_index)}"
                  f"{role_line}"
                  f"{self._memory_text()}"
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
        self.my_actions.append(word if word in LLM_ACTIONS else "stay")   #what was really played
        self.prev_state = state
        info = {"tokens": tokens, "invalid": word not in LLM_ACTIONS}
        return LLM_ACTIONS.get(word, Action.STAY), info