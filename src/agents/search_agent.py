"""SearchAgent: an Overcooked-AI player driven by Feride's search code (src/agents/search.py).

Step 1 of PLAN_GAME_SIDE.md, written step by step.

Inherited from overcooked_ai_py.agents.agent.Agent (do not rewrite these):
    set_agent_index(i)  -> stores self.agent_index (0 or 1); called by AgentPair
    set_mdp(mdp)        -> stores self.mdp (layout + rules); called by OvercookedEnv before play
"""

from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action, Direction
import time

from src.agents.search import (choose_subtask, NextAction, held_item, job_pickup,
                               walkable_area, is_usable, pot_state)


class SearchAgent(Agent):
    """One chef that picks a job and plans its moves with a search algorithm."""

    def __init__(self, search, partner_model, max_nodes=5000, depth_limit=25, use_convention=False):
        # Settings that stay fixed for the whole game.
        self.search = search                  # a search function, e.g. astar_search
        self.partner_model = partner_model    # its own partner-model object, e.g. StayPartner()
        self.max_nodes = max_nodes            # node budget per search
        self.depth_limit = depth_limit        # maximum plan depth per search
        self.use_convention = use_convention  # "lowest index wins ties" (AIMA 18.1.4), see below
        super().__init__()   # last: the base class calls self.reset(), which may use the above

    def reset(self):
        """Called between episodes. Clear anything that belongs to one game only."""
        self.partner_model.reset()

    # ---- Dish rule (Step 3, Failure B) -------------------------------------------------------
    # In search.py, choose_subtask only gives an empty-handed chef the get_dish job if no dish is
    # "taken", and it counts a dish lying on a counter as taken. In Forced Coordination the chef
    # at the pots then never collects the dish its partner handed over, and no soup is delivered.
    # Corrected rule (only jobs this chef can actually complete from its own area, cf. applicable
    # actions, AIMA 4th ed. Section 3.1):
    #   an empty-handed chef gets get_dish (from a dish pile OR a counter it can reach) if it can
    #   reach a pot with a soup cooking or ready, and no chef already holds a dish or a soup.
    # A chef that cannot reach any pot never takes a dish from a counter, so a dish handed over
    # is not picked back up (no ping-pong). Temporary local override: to discuss with Feride.

    def _dish_rule(self, state, job):
        """Return get_dish when the corrected rule applies; otherwise the job unchanged."""
        me = self.agent_index
        if held_item(state.players[me]) is not None or job.name in ("get_dish", "start_cooking"):
            return job                                    # starting a full pot comes first
        if any(held_item(p) in ("dish", "soup") for p in state.players):
            return job                                    # someone already has a dish or soup

        area = walkable_area(self.mdp, state.players[me].position)    # tiles this chef can walk on
        soup_here = any(pot_state(state, p)[1] in ("cooking", "ready") and is_usable(p, area)
                        for p in self.mdp.get_pot_locations())
        if not soup_here:
            return job                                    # no soup this chef could collect

        counters = set(self.mdp.get_counter_locations())
        sources = {d for d in self.mdp.get_dish_dispenser_locations() if is_usable(d, area)}
        sources |= {c for c, obj in state.objects.items()
                    if c in counters and obj.name == "dish" and is_usable(c, area)}
        return job_pickup(me, "dish", sources) if sources else job

    # ---- Stricter goal test for put_onion_in_pot (Step 3) -------------------------------------
    # The goal test in search.py (job_put_onion_in_pot) is "our hands are empty AND the pots
    # hold more onions than at the start". It checks a TEAM outcome, so in our imagination the
    # PARTNER's onion can satisfy it while we just drop our own onion on a counter. That caused
    # the "politeness" livelock. Here we only accept states where OUR onion went into the pot.
    # Temporary local override: to be discussed with Feride whether search.py changes instead.

    def _own_goal(self, state, job):
        """Return the job, with a goal test that only credits our own onion for put_onion_in_pot."""
        if job.name != "put_onion_in_pot":
            return job
        me = self.agent_index
        pots = self.mdp.get_pot_locations()
        counters = set(self.mdp.get_counter_locations())

        def onions_in_pots(s):
            return sum(len(s.objects[p].ingredients) for p in pots if p in s.objects)

        def onions_on_counters(s):
            return {c for c in counters if c in s.objects and s.objects[c].name == "onion"}

        start_onions = onions_in_pots(state)
        start_counter_onions = onions_on_counters(state)

        def is_goal(s, reward):
            return (held_item(s.players[me]) is None                     # our hands are empty
                    and onions_in_pots(s) > start_onions                  # a pot got an onion
                    and onions_on_counters(s) <= start_counter_onions)    # ours wasn't left on a counter

        return NextAction(job.name, job.targets, is_goal, job.heuristic)

    # ---- Convention: lowest index wins ties (Step 3) -----------------------------------------
    # AIMA 4th ed., Section 18.1.4: a convention is "any constraint on the selection of joint
    # plans". Ours: when both chefs would move into the same tile, or swap places, chef 0 goes
    # and chef 1 yields. Each chef applies the same rule inside its own search, so both imagine
    # the same outcome of a conflict.

    def _destination(self, position, move):
        """Tile a chef ends on after `move` (walls, counters and non-moves leave it in place)."""
        if move in Direction.ALL_DIRECTIONS:
            nxt = (position[0] + move[0], position[1] + move[1])
            if nxt in self._floor():
                return nxt
        return position

    def _floor(self):
        """Walkable tiles of the current kitchen (cached per kitchen)."""
        if getattr(self, "_floor_mdp", None) is not self.mdp:
            self._floor_tiles = set(self.mdp.get_valid_player_positions())
            self._floor_mdp = self.mdp
        return self._floor_tiles

    def _conflict(self, s, other, my_move, partner_move):
        """True if BOTH chefs try to move and would collide: into the same tile, or swapping.

        A chef that stays on its tile keeps it: if the other one walks into it, Overcooked just
        blocks the walker. That is not a tie, so the convention does not apply.
        """
        mine, theirs = s.players[self.agent_index].position, s.players[other].position
        my_dest, their_dest = self._destination(mine, my_move), self._destination(theirs, partner_move)
        both_moving = my_dest != mine and their_dest != theirs
        same_tile = both_moving and my_dest == their_dest
        swap = both_moving and my_dest == theirs and their_dest == mine
        return same_tile or swap

    def action(self, state):
        """Called by the game every time step.

        Receives the current OvercookedState.
        Must return (action, info_dict), where action is one of Action.ALL_ACTIONS.
        """
        # Let the partner model see the REAL state, so it can learn the partner's last move.
        # Done first, before any early return, so no step is ever skipped.
        self.partner_model.observe(state, 1 - self.agent_index)
        return self.refine(state, self.choose_job(state))

    def choose_job(self, state):
        """Job chooser: picks our chef's next sub-goal (get_onion, deliver, ...)
        from what it holds and the pot status. self.mdp (the kitchen) is set by Overcooked.
        (In AIMA 11.4 terms the job is a high-level action, HLA; see src/llm/llm_job_partner.py.)"""
        job = choose_subtask(state, self.mdp, self.agent_index)
        job = self._dish_rule(state, job)  # corrected dish rule (see above)
        return self._own_goal(state, job)  # stricter goal test for put_onion_in_pot (see above)

    def refine(self, state, job):
        """Search for a plan that completes `job` and return (first move, info_dict).

        Replans from the real state every step. Used by action() and by LLMJobPartner.
        """
        # Index of the other chef: 0 -> 1, 1 -> 0 (self.agent_index is set by AgentPair).
        other = 1 - self.agent_index

        # Nothing useful to do right now: stand still, no search needed.
        if job.name == "wait":
            return Action.STAY,  {"job": "wait", "found": False, "plan_length": 0,"nodes": 0, "time": 0.0}

        # successors(s) is handed to the search, which calls it for every imagined state s it
        # expands. It yields (our move, resulting state, team reward) for each of our 6 moves.
        def successors(s):
            # How many steps the imagined state s is ahead of the real state.
            depth = s.timestep - state.timestep

            # Guess the partner's move at this point of the imagined future (partner model).
            partner_move = self.partner_model.predict(s, other, depth)

            # Option B (2026-11-14): at the first step, if the partner's plan is ambiguous, chef 1
            # considers EVERY plausible first move of chef 0 (a set of possible outcomes, AIMA
            # 4.3) and yields if any of them conflicts. Only partner models that can list their
            # possible moves (PlanRecognitionPartner) support this.
            possible = None
            if (self.use_convention and self.agent_index == 1 and depth == 0
                    and hasattr(self.partner_model, "possible_moves")):
                possible = self.partner_model.possible_moves(s, other)

            for my_move in Action.ALL_ACTIONS:
                their_move = partner_move
                if self.use_convention and self._conflict(s, other, my_move, partner_move):
                    if self.agent_index == 1:
                        continue              # chef 1 may not take a contested tile: skip this move
                    their_move = Action.STAY  # chef 0 wins the tie: the partner yields
                if possible and any(self._conflict(s, other, my_move, m) for m in possible):
                    continue                  # chef 1 yields to ANY plausible move of chef 0

                # Joint action = (chef 0's move, chef 1's move); our move goes in our own slot.
                joint = (my_move, their_move) if self.agent_index == 0 else (their_move, my_move)

                # Simulate one step from s. This does not change the real game.
                next_state, info = self.mdp.get_state_transition(s, joint)

                # Team reward for this step: 20 if either chef delivered a soup, else 0.
                yield my_move, next_state, sum(info["sparse_reward_by_agent"])

        # Run the search algorithm chosen in __init__ (bfs, dls, ids, astar or greedy)
        # from the real state, toward the job's goal.
        start = time.perf_counter()
        result = self.search(state, successors, job.is_goal, heuristic=job.heuristic,
                             max_nodes=self.max_nodes, depthLimit=self.depth_limit)
        elapsed = time.perf_counter() - start
        step_info = {
                    "job": job.name,                     # sub-goal chosen this step, e.g. "get_onion"
                    "found": result.found,               # did the search reach the job's goal?
                    "plan_length": len(result.plan),     # moves in the plan (0 if none)
                    "nodes": result.nodeExpanded,        # nodes expanded by the search
                    "time": elapsed,                     # seconds spent searching
                    }
        # Plan found with at least one move: execute only its first move.
        # The agent replans from scratch on the next step.
        if result.found and result.plan:
            return result.plan[0], step_info

        # Already at the goal (empty plan) or no plan within the limits: stay still and retry
        # next step.
        return Action.STAY, step_info
