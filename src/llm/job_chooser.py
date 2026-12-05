"""Job selection by the LLM (owner: Feride).

Interface:
    choose_subgoal(state, feasible) -> (subgoal_name, info)
    - feasible: names of the HLAs whose preconditions hold right now; choose only from it.
    - Return one name from feasible. If GPT's answer is not in feasible, return None and
      set info["invalid"] = True (the agent then applies its fallback).
    - info must include "tokens" (0 if no API call) and "invalid".
    - Called only when the previous HLA finished or got stuck, not every step.
    - Keep memory (own recent jobs, partner's recent moves/jobs) inside the class; clear it in reset().
"""

import os
import random
from types import SimpleNamespace
from dotenv import load_dotenv
from openai import OpenAI

# Instructions for GPT to pick a sub-goal
SUBGOAL_RULES = """You are a chef in Overcooked-AI, playing with a partner. Goal: deliver as many onion
soups as possible, as fast as possible. You choose WHAT to do next (a job); the moves
to do it are planned for you.

How a soup is made in this version of the game:
1. Put 3 onions in a pot.
2. A full pot does NOT cook by itself: someone must choose start_cooking.
3. The soup cooks for 20 steps.
4. Take the ready soup with a dish (get_soup) and deliver it to the serving window.

Jobs:
- get_onion: pick up an onion.
- put_onion_in_pot: add the onion you hold to a pot.
- start_cooking: start a full pot. Do this as soon as a pot has 3 onions.
- get_dish: pick up a dish, for a soup that is cooking or ready.
- wait_by_pot: hold your dish next to a cooking pot until the soup is ready.
- get_soup: take a ready soup with your dish.
- deliver: bring the soup to the serving window.
- place_on_counter: put what you hold on a counter so your partner can use it.
- step_aside: move out of your partner's way.
- wait: stay still. Choose it only if no other job helps the next soup.

Teamwork:
- Your partner may already be doing a job. Do not duplicate it: one chef is enough
  to start a pot or to fetch the dish for one soup.
- Prefer the job that gets the next soup delivered soonest.

Answer with exactly one job name from the list you are given, and nothing else."""

# How many past subgoals (with what the partner held) go into the prompt
MEMORY_SIZE = 3

# What the player is holding (onion, dish, soup), or "nothing" if empty
def held_item_name(player):
    return player.held_object.name if player.held_object else "nothing"

# Pots and soups as text: GPT does not see the map, so it needs the pot status here
def pots_text(state):
    lines = []
    for pos, obj in state.objects.items():
        if obj.name != "soup":
            continue                      # onions or dishes on counters
        n = len(obj.ingredients)
        if obj.is_ready:
            lines.append(f"{pos}: soup ready")
        elif obj.is_cooking:
            lines.append(f"{pos}: soup cooking")
        else:
            lines.append(f"{pos}: {n} onion(s), not cooking")
    return "; ".join(lines) or "all pots empty"

# Soup order the fake GPT follows, most useful job first
FAKE_ORDER = ["deliver", "get_soup", "start_cooking", "put_onion_in_pot", "get_dish", "get_onion",
              "place_on_counter", "wait_by_pot", "step_aside", "wait"]

# Fake GPT for runs without a real key: picks the first allowed job in FAKE_ORDER, or a random one with probability FAKE_GPT_NOISE
class FakeGPT:

    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.noise = float(os.environ.get("FAKE_GPT_NOISE", 0))

    def create(self, **kwargs):
        prompt = kwargs["messages"][1]["content"]
        line = [l for l in prompt.split("\n") if l.startswith("Jobs you can do now:")][0]
        jobs = line.split(":")[1].strip(" .").split(", ")
        if random.random() < self.noise:
            pick = random.choice(jobs)
        else:
            pick = min(jobs, key=lambda job: FAKE_ORDER.index(job) if job in FAKE_ORDER else len(FAKE_ORDER))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=pick))],
                               usage=SimpleNamespace(total_tokens=0))

# v3: GPT picks the chef's next sub-goal, A* in LLMJobAgent does the moves. The old LLMPartner stays as v2
# The agent sets self.mdp (kitchen map) and self.agent_index (which chef) before calling choose_subgoal
# GPT chooses only from feasible (the jobs possible right now). An answer not in feasible becomes wait and is marked invalid; it is not cached
# With FAKE_GPT=1 in the environment, FakeGPT answers instead of the real GPT
class LLMJobChooser:

    def __init__(self, model=None):
        load_dotenv()
        self.model = model or os.environ["OPENAI_MODEL"]
        self.client = OpenAI()
        if os.environ.get("FAKE_GPT"):
            self.client = FakeGPT()
        self.mdp = None
        self.agent_index = 1
        self.reset()

    def reset(self):
        self.answers = {}
        self.memory = []
        self.last_invalid = False

    # GPT picks one subgoal, using memory of its last subgoals and what the partner held
    def choose_subgoal(self, state, feasible):
        me = state.players[self.agent_index]
        partner = state.players[1 - self.agent_index]
        past = ", ".join(f"{goal} (partner held {item})" for goal, item in self.memory[-MEMORY_SIZE:]) or "none"
        kitchen = self.mdp.state_string(state) if self.mdp else ""
        warning = "Your last answer was not valid. Answer with one job from the list.\n" if self.last_invalid else ""
        prompt = (f"{kitchen}\n"
                  f"You are chef {self.agent_index} and hold {held_item_name(me)}. "
                  f"Your partner holds {held_item_name(partner)}.\n"
                  f"Pots and soups: {pots_text(state)}\n"
                  f"Your last subgoals: {past}.\n"
                  f"{warning}"
                  f"Jobs you can do now: {', '.join(feasible)}.\n"
                  f"Your next subgoal?")
        tokens = 0
        word = self.answers.get(prompt)
        if word is None:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": SUBGOAL_RULES},
                          {"role": "user", "content": prompt}])
            word = response.choices[0].message.content.strip().strip('."').lower()
            tokens = response.usage.total_tokens
            if word in feasible:
                self.answers[prompt] = word
        subgoal = word if word in feasible else "wait"
        info = {"tokens": tokens, "invalid": word not in feasible}
        self.last_invalid = info["invalid"]
        if not info["invalid"]:
            self.memory.append((subgoal, held_item_name(partner)))
        return subgoal, info