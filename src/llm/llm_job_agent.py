"""Hybrid agent (AIMA 4th ed., section 11.4): the LLM chooses a high-level action (HLA)
from the feasible ones, and A* search refines it into primitive actions."""

from overcooked_ai_py.mdp.actions import Action


from src.agents.search_agent import SearchAgent
from src.agents.hla import feasible_subtasks

HLA_TIMEOUT = 25   # steps before an unfinished HLA counts as stuck
STUCK_STEPS = 5    # steps without a plan, or without progress, before it counts as stuck
YIELD_STEPS = 2    # steps chef 1 stays still when stuck

class LLMJobAgent(SearchAgent):
    """A search chef whose next HLA is chosen by a chooser (GPT) instead of choose_subtask."""

    def __init__(self, search, partner_model, chooser, max_nodes=5000, depth_limit=25,
                 use_convention=False):
        self.chooser = chooser   # before super().__init__(), because it calls reset()
        super().__init__(search, partner_model, max_nodes, depth_limit, use_convention)

    def reset(self):
        """Called between games: clear everything that belongs to one game."""
        super().reset()                    # resets the partner model
        if hasattr(self.chooser, "reset"):
            self.chooser.reset()           # the chooser's own memory (Feride's part)
        self.current_hla = None            # the NextAction being executed
        self.steps_on_hla = 0              # timeout counter
        self.steps_without_plan = 0        # search found nothing, in a row
        self.best_distance = None          # closest we got to the HLA's targets
        self.steps_without_progress = 0    # steps since best_distance improved
        self.yield_left = 0                # "stay" steps left while yielding
        self.excluded = None               # HLA name to skip in the next choice
        self.wait_names = None             # feasible HLAs when "wait" was chosen

    def _feasible(self, state):
        """Applicable HLAs: feasible_subtasks plus the v2 dish rule (inherited from SearchAgent)."""
        options = feasible_subtasks(state, self.mdp, self.agent_index)
        fixed = self._dish_rule(state, options[0])
        if fixed.name == "get_dish" and all(o.name != "get_dish" for o in options):
            options.insert(0, fixed)   # first, as the search chef would pick it
        return options
    
    def action(self, state):
        """Called by the game every time step. Returns (action, info).

        Hybrid agent (AIMA 11.4): keep the current HLA while it is still useful; ask the chooser
        (GPT) for a new one only when the HLA is done, no longer applicable, or stuck; then
        refine the HLA into one primitive action with the inherited search (A*).
        """
        # Index of the other chef: 0 -> 1, 1 -> 0 (self.agent_index is set by AgentPair).
        other = 1 - self.agent_index

        # Let the partner model see the REAL state, so it can learn the partner's last move.
        # Done first, before any early return, so no step is ever skipped.
        self.partner_model.observe(state, other)

        # Yield (v3 coordination rule): the convention "chef 0 has priority, chef 1 gives way"
        # (AIMA 18.1.4), extended from tile conflicts inside the search to stuck HLAs. When an HLA
        # gets stuck, chef 1 stays still for YIELD_STEPS steps, then chooses a new HLA. This breaks
        # the symmetry when the two chefs keep blocking or mirroring each other.
        
        if self.yield_left > 0:
            self.yield_left -= 1
            return Action.STAY, {"job": "yield", "found": False, "plan_length": 0, "nodes": 0, "time": 0.0, "tokens": 0, "invalid": False}

        options = self._feasible(state)
        names = [o.name for o in options]

        hla = self.current_hla
        stuck = hla is not None and (
            self.steps_on_hla >= HLA_TIMEOUT             # too long
            or self.steps_without_plan >= STUCK_STEPS    # no plan found
            or self.steps_without_progress >= STUCK_STEPS  # no progress
        )

        need_new = (
            hla is None                                          # no HLA yet (start of the game)
            or (hla.name != "wait" and hla.is_goal(state, 0))    # case 1: done
            or (hla.name == "wait" and names != self.wait_names) # wait ends when the options change
            or hla.name not in names                             # case 2: no longer applicable
            or stuck                                             # case 3: stuck
        )

        chooser_info = {"tokens": 0, "invalid": False}
        if need_new:
            # Case 3, stuck: don't offer the same HLA again
            if stuck:
                self.excluded = hla.name
                self.current_hla = None
                # Yield: chef 1 gives way for a few steps, then re-chooses
                if self.agent_index == 1:
                    self.yield_left = YIELD_STEPS
                    return Action.STAY, {"job": "yield", "found": False, "plan_length": 0, "nodes": 0, "time": 0.0, "tokens": 0, "invalid": False}
            # Feasible HLAs minus the stuck one (if that leaves nothing, keep them all)
            allowed_names = [n for n in names if n != self.excluded] or names

            self.chooser.mdp = self.mdp # the chooser needs the kitchen map
            self.chooser.agent_index = self.agent_index  # and which chef it plays (matters for hybrid+hybrid)
            name, chooser_info = self.chooser.choose_subgoal(state, allowed_names)

            name, chooser_info = self.chooser.choose_subgoal(state, allowed_names)
            if name not in allowed_names: # invalid answer from GPT
                name = allowed_names[0]   # fallback: the search chef's own choice
                chooser_info["invalid"] = True

            # From the name to the HLA object (name is always in options, so this finds it)
            chosen = next(o for o in options if o.name == name)

            # Store the new HLA and reset the counters
            self.current_hla = self._own_goal(state, chosen)   # v2 rule, same as the search chef
            self.steps_on_hla = 0
            self.steps_without_plan = 0
            self.best_distance = None
            self.steps_without_progress = 0
            self.excluded = None
            self.wait_names = names # remember the options, so "wait" ends when they change

        # Refinement (AIMA 11.4): A* turns the HLA into one primitive move
        action, info = self.refine(state, self.current_hla)

        #update the stuck counters
        self.steps_on_hla +=1
        if self.current_hla.name != "wait":
            if info["found"]:
                self.steps_without_plan = 0
            else:
                self.steps_without_plan += 1

            # Progress: did we get closer to the HLA's targets than ever before?
            distance = self.current_hla.heuristic(state)
            if self.best_distance is None or distance < self.best_distance:
                self.best_distance = distance         # new record: closer than ever
                self.steps_without_progress = 0       # progress made: the streak is broken
            else:
                self.steps_without_progress += 1      # not closer: one more step without progress

        # Add the chooser's cost to this step's info (tokens = 0 when GPT wasn't called)
        info["tokens"] = chooser_info.get("tokens", 0)
        info["invalid"] = chooser_info.get("invalid", False)
        return action, info


class FirstFeasibleChooser:
    """Fake chooser for testing: always picks the first feasible HLA (the search chef's choice).
    No GPT, no tokens. If the hybrid with this chooser plays like search + search,
    the agent works, and any later difference comes from GPT's choices."""

    def choose_subgoal(self, state, feasible):
        return feasible[0], {"tokens": 0, "invalid": False}      