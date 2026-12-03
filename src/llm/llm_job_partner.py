#The hybrid LLM chef: hierarchical planning (AIMA 4th ed., section 11.4)
#GPT chooses a HIGH-LEVEL ACTION (HLA = one job from src/agents/search.py, e.g. get_onion);
#A* search REFINES that HLA into PRIMITIVE ACTIONS (up, down, left, right, stay, interact)
#Used by scripts/play_agents.py for the teams search+llmjobs and llmjobs+llmjobs

import os
import re
from collections import deque
from dotenv import load_dotenv
from openai import OpenAI

from src.agents.search import (ALGORITHMS, held_item, is_usable, job_deliver, job_idle, job_pickup,
                               job_place_on_counter, job_put_onion_in_pot, job_start_cooking,
                               job_wait_by, pot_state, walkable_area)
from src.agents.search_agent import SearchAgent
from src.llm.llm_partner import ROLES

MEMORY = 3          #how many recent HLAs the chef remembers
MAX_FAILS = 5       #refinement failures in a row before an HLA counts as impossible
MAX_HLA_STEPS = 25  #an HLA not done after this many steps counts as impossible (e.g. two chefs
                    #blocking each other head-on: A* finds a plan every step, but it never works)
WAIT_STEPS = 5      #a waiting HLA ends after this many steps even if nothing changed
WAITING_HLAS = ("wait", "wait_by_pot")   #HLAs with no end of their own (see _hla_done)

#The HLA library: the job names of search.py (choose_subtask) and what each one does
LLM_JOB_RULES = """You are a chef in Overcooked, playing with a partner. Goal: deliver as many onion
soups as possible: 3 onions in a pot, start cooking, wait until the soup is ready, take it with a
dish, bring it to the serving window. You choose a high-level job; a planner does the moves.
Jobs:
  get_onion         pick up an onion (from the onion pile or a counter)
  get_dish          pick up a dish (from the dish pile or a counter)
  get_soup          with a dish in hand, take the ready soup from a pot
  put_onion_in_pot  put the onion you hold into a pot
  start_cooking     start cooking a pot that holds 3 onions
  deliver           bring the soup you hold to the serving window
  place_on_counter  put what you hold on a counter (to pass it to your partner)
  wait_by_pot       with a dish in hand, stand facing the cooking pot
  step_aside        move off a tile your partner needs
  wait              do nothing until something changes
Choose ONLY from the jobs listed as possible now. Answer in exactly this format:
Explanation: <one short sentence>
Job: <job name>"""


#A chef whose HLA is chosen by GPT and refined by the SearchAgent machinery (A*, the same
#partner model and convention). GPT is asked only when there is no current HLA, or it is done
#or impossible; while an HLA is executing, every step replans from the real state with no GPT
#call. Answers are cached on the full prompt, like LLMPartner.
class LLMJobPartner(SearchAgent):

    def __init__(self, partner_model, model=None, use_convention=False, verbose=False):
        load_dotenv()
        self.model = model or os.environ["OPENAI_MODEL"]
        self.client = OpenAI()
        self.verbose = verbose               #print feasible HLAs + GPT's answer at each GPT decision
        super().__init__(ALGORITHMS["astar"], partner_model, use_convention=use_convention)

    def reset(self):
        super().reset()
        self.answers = {}                    #prompt -> GPT's answer text
        self.hla = None                      #current HLA (a NextAction from search.py)
        self.hla_situation = None            #situation when the HLA was chosen (for waiting HLAs)
        self.recent_hlas = deque(maxlen=MEMORY)
        self.fails = 0                       #refinement failures in a row for the current HLA
        self.hla_steps = 0                   #steps spent executing the current HLA
        self.hla_log = []                    #(timestep, HLA name, "gpt" / "fallback" / "only option")

    # ---- HLA library: which HLAs are applicable now ---------------------------------------------
    # Same job constructors and reachability tests as choose_subtask, but ALL applicable HLAs are
    # listed (choose_subtask returns only the first one by its fixed priority order).

    def feasible_hlas(self, state):
        me, mdp = self.agent_index, self.mdp
        partner = state.players[1 - me]
        region = walkable_area(mdp, state.players[me].position)

        def reach(tiles):
            return {t for t in tiles if is_usable(t, region)}

        pots = {p: pot_state(state, p)[1] for p in mdp.get_pot_locations()}
        my_pots = reach(pots)
        counters = set(mdp.get_counter_locations())
        on_counter = {c: obj.name for c, obj in state.objects.items() if c in counters}
        empty = reach(c for c in counters if c not in state.objects)
        handoff = set() if partner.position in region else \
            {c for c in empty if is_usable(c, walkable_area(mdp, partner.position))}

        held = held_item(state.players[me])
        hlas = []
        if held is None:
            for item, piles in (("onion", mdp.get_onion_dispenser_locations()),
                                ("dish", mdp.get_dish_dispenser_locations())):
                sources = reach(piles) | reach(c for c, name in on_counter.items() if name == item)
                if sources:
                    hlas.append(job_pickup(me, item, sources))
            full = {p for p in my_pots if pots[p] == "full_idle"}
            if full:
                hlas.append(job_start_cooking(state, mdp, me, full))
        elif held == "onion":
            needy = {p for p in my_pots if pots[p] in ("empty", "filling")}
            if needy:
                hlas.append(self._own_goal(state, job_put_onion_in_pot(state, mdp, me, needy)))
        elif held == "dish":
            ready = {p for p in my_pots if pots[p] == "ready"}
            cooking = {p for p in my_pots if pots[p] == "cooking"}
            if ready:
                hlas.append(job_pickup(me, "soup", ready))
            if cooking:
                hlas.append(job_wait_by(me, cooking))
        elif held == "soup":
            serving = reach(mdp.get_serving_locations())
            if serving:
                hlas.append(job_deliver(me, serving))
        if held is not None and (handoff or empty):
            hlas.append(job_place_on_counter(state, me, handoff or empty))
        hlas.append(job_idle(state, mdp, me, region))       #wait, or step_aside if in the way
        return {hla.name: hla for hla in hlas}

    # ---- Is the current HLA finished? -------------------------------------------------------------

    def _situation(self, state):
        """Abstract state: held items, pot contents, counter items (what the GPT summary shows)."""
        counters = set(self.mdp.get_counter_locations())
        return (tuple(held_item(p) for p in state.players),
                tuple(pot_state(state, p) for p in self.mdp.get_pot_locations()),
                tuple(sorted((c, o.name) for c, o in state.objects.items() if c in counters)))

    def _hla_done(self, state):
        name = self.hla.name
        if name in WAITING_HLAS:                 #their goal holds at once: they last until the
            return (self._situation(state) != self.hla_situation     #situation changes, or
                    or self.hla_steps >= WAIT_STEPS)                  #for at most WAIT_STEPS
        if name == "deliver":                    #its goal test uses the reward of the search path
            return held_item(state.players[self.agent_index]) != "soup"
        return self.hla.is_goal(state, 0)

    # ---- Ask GPT for the next HLA ----------------------------------------------------------------

    def _prompt(self, state, feasible):
        me = self.agent_index
        held = [held_item(p) or "nothing" for p in state.players]
        pots = [f"pot at {p}: {n} onion(s), {status}"
                for p in self.mdp.get_pot_locations() for n, status in [pot_state(state, p)]]
        counters = set(self.mdp.get_counter_locations())
        items = [f"{o.name} at {c}" for c, o in sorted(state.objects.items()) if c in counters]
        role = ROLES.get(self.mdp.layout_name, {}).get(me)
        lines = [f"You are chef {me}. Chef 0 holds {held[0]}, chef 1 holds {held[1]}.",
                 "Pots: " + "; ".join(pots) + ".",
                 "Items on counters: " + ("; ".join(items) if items else "none") + "."]
        if role:
            lines.append(role)
        lines.append("Your last jobs: " + (", ".join(self.recent_hlas) or "none yet") + ".")
        lines.append("Jobs possible now: " + ", ".join(feasible) + ".")
        return "\n".join(lines)

    def _ask_gpt(self, prompt):
        """Return (job name or None, tokens used; 0 when the answer came from the cache)."""
        tokens = 0
        if prompt not in self.answers:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": LLM_JOB_RULES},
                          {"role": "user", "content": prompt}])
            self.answers[prompt] = response.choices[0].message.content
            tokens = response.usage.total_tokens
        match = re.search(r"Job:\s*([A-Za-z_]+)", self.answers[prompt])
        return (match.group(1).lower() if match else None), tokens

    def _choose_hla(self, state):
        """Pick a new HLA; return (tokens, invalid)."""
        feasible = self.feasible_hlas(state)
        tokens, invalid = 0, False
        if len(feasible) == 1:                   #nothing to choose: no GPT call
            self.hla, source = next(iter(feasible.values())), "only option"
        else:
            prompt = self._prompt(state, feasible)
            name, tokens = self._ask_gpt(prompt)
            if name in feasible:
                self.hla, source = feasible[name], "gpt"
            else:                                #not applicable now: SearchAgent's choice instead
                self.hla, source, invalid = self.choose_job(state), "fallback", True
            if self.verbose:
                self._print_decision(state, feasible, self.answers[prompt], tokens, invalid)
        self.hla_situation = self._situation(state)
        self.recent_hlas.append(self.hla.name)
        self.fails = self.hla_steps = 0
        self.hla_log.append((state.timestep, self.hla.name, source))
        return tokens, invalid

    def _print_decision(self, state, feasible, answer, tokens, invalid):
        """--verbose-llm: the applicable HLAs and GPT's Explanation / Job for this decision."""
        explanation = re.search(r"Explanation:\s*(.*)", answer)
        job = re.search(r"Job:\s*(.*)", answer)
        cost = f"{tokens} tokens" if tokens else "cached answer, no API call"
        print(f"[t={state.timestep} chef {self.agent_index} GPT] feasible HLAs: {', '.join(feasible)}\n"
              f"    Explanation: {explanation.group(1).strip() if explanation else '(missing)'}\n"
              f"    Job: {job.group(1).strip() if job else '(missing)'}  ({cost})"
              + (f"  -> invalid, fallback HLA: {self.hla.name}" if invalid else ""))

    # ---- One time step ----------------------------------------------------------------------------

    def action(self, state):
        self.partner_model.observe(state, 1 - self.agent_index)    #every step, as SearchAgent
        needs_new = (self.hla is None or self._hla_done(state)
                     or self.hla.name not in self.feasible_hlas(state)    #no longer applicable
                     or self.fails >= MAX_FAILS                           #refinement keeps failing
                     or self.hla_steps >= MAX_HLA_STEPS)                  #no progress
        tokens, invalid = self._choose_hla(state) if needs_new else (0, False)

        move, search_info = self.refine(state, self.hla)        #refinement: HLA -> primitive action
        no_plan = self.hla.name not in WAITING_HLAS and not search_info["found"]
        self.fails = self.fails + 1 if no_plan else 0
        self.hla_steps += 1
        return move, {"tokens": tokens, "invalid": invalid, "nodes": search_info["nodes"]}
