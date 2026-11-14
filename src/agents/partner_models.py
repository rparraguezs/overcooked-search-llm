"""Partner models for SearchAgent (Step 3 of PLAN_GAME_SIDE.md).

A partner model predicts the other chef's move inside our search. It has the same interface
as Feride's models in src/agents/search.py (StayPartner, ContinuePartner):
    reset()                              -> forget everything (new game)
    observe(state, partner_index)        -> look at the REAL state once per step
    predict(state, partner_index, depth) -> the partner's move in an (imagined) state
and one extra method used by the convention in SearchAgent:
    possible_moves(state, partner_index) -> every first move the partner might plausibly make

PlanRecognitionPartner implements plan recognition (AIMA 4th ed., Section 18.1.4): infer the
partner's goal from what we can observe, then predict that it keeps moving toward that goal.
    1. Candidate targets from OBSERVABLE facts: what the partner holds and the status of the
       pots (e.g. empty hands and a pot that needs onions -> an onion pile).
    2. Comparing the partner's distance to each candidate in the previous and current step
       picks the target it is heading to (the distance got smaller).
    3. Prediction: one step toward that target; when next to it, turn to face it, then INTERACT.
    4. Ambiguity: AIMA says plan recognition works only when the other agent's actions
       determine its plan "unambiguously". When the partner did not move, or several
       candidates are equally likely, the recognition is marked ambiguous and
       possible_moves() returns the first step toward EVERY such candidate (a set of possible
       outcomes, like the RESULTS function for nondeterministic actions, AIMA Section 4.3).
"""

from overcooked_ai_py.mdp.actions import Action, Direction

from src.agents.search import manhattan_distance, held_item, pot_state


class PlanRecognitionPartner:
    """Predicts the partner's moves by recognizing which target it is heading to."""

    def __init__(self, kitchen):
        # The kitchen (OvercookedGridworld) is needed to know where the targets are.
        self.kitchen = kitchen
        self.floor = set(kitchen.get_valid_player_positions())   # tiles a chef can stand on
        self.reset()

    def reset(self):
        """New game: forget the partner's previous position and recognized target."""
        self.previous_position = None
        self.target = None          # tile the partner is believed to be heading to
        self.target_held = None     # what the partner held when that target was recognized
        self.ambiguous = True       # no observation yet: we do not know its plan
        self.plausible = []         # equally likely targets when the recognition is ambiguous

    # ---- step 1: candidate targets from observable facts ------------------------------------

    def candidate_targets(self, state, held):
        """Tiles the partner may be heading to, given what it holds and the pot status.

        Option A (2026-11-14): use pot status so impossible goals are not candidates, e.g. an
        empty-handed chef has no reason to go to a pot that is not full.
        """
        k = self.kitchen
        pots = {p: pot_state(state, p)[1] for p in k.get_pot_locations()}
        needs_onion = [p for p, st in pots.items() if st in ("empty", "filling")]
        soup_coming = [p for p, st in pots.items() if st in ("cooking", "ready")]
        full_idle = [p for p, st in pots.items() if st == "full_idle"]

        if held is None:
            targets = list(full_idle)                                   # start a full pot
            if soup_coming:
                targets += k.get_dish_dispenser_locations()             # fetch a dish
            if needs_onion:
                targets += k.get_onion_dispenser_locations()            # fetch an onion
            return targets or k.get_onion_dispenser_locations()
        if held == "onion":
            return needs_onion or k.get_pot_locations()                 # into a pot that needs it
        if held == "dish":
            return soup_coming or k.get_pot_locations()                 # collect a soup
        if held == "soup":
            return k.get_serving_locations()                            # deliver it
        return []

    def nearest_all(self, position, targets):
        """All targets at the smallest distance (more than one = a tie)."""
        if not targets:
            return []
        best = min(manhattan_distance(position, t) for t in targets)
        return [t for t in targets if manhattan_distance(position, t) == best]

    # ---- step 2: recognize the target from real observations --------------------------------

    def observe(self, state, partner_index):
        """Called once per real step: update the belief about the partner's target."""
        player = state.players[partner_index]
        position, held = player.position, held_item(player)
        targets = self.candidate_targets(state, held)

        moved = self.previous_position is not None and position != self.previous_position
        if moved:
            # Targets the partner got closer to since the previous step.
            closer = [t for t in targets
                      if manhattan_distance(position, t) < manhattan_distance(self.previous_position, t)]
            best = self.nearest_all(position, closer) or self.nearest_all(position, targets)
        else:
            # It did not move (turned, interacted, stayed): keep the old belief if it still fits,
            # otherwise fall back to the nearest candidates.
            best = [self.target] if (self.target in targets and held == self.target_held) \
                else self.nearest_all(position, targets)

        self.target = best[0] if best else None
        self.target_held = held
        # Step 4 (option B): ambiguous if the movement told us nothing or several targets tie.
        self.ambiguous = (not moved) or len(best) > 1
        self.plausible = best
        self.previous_position = position

    # ---- step 3: predict the partner's move in any (imagined) state --------------------------

    def step_toward(self, player, target):
        """One move toward `target`: walk closer; when adjacent, turn to face it, then INTERACT."""
        if target is None:
            return Action.STAY
        position = player.position
        dx, dy = target[0] - position[0], target[1] - position[1]
        if abs(dx) + abs(dy) == 1:                 # next to the target
            facing = (dx, dy)
            return Action.INTERACT if player.orientation == facing else facing   # turn, then use
        options = [d for d in Direction.ALL_DIRECTIONS
                   if (position[0] + d[0], position[1] + d[1]) in self.floor]
        best = min(options, key=lambda d: manhattan_distance((position[0] + d[0], position[1] + d[1]), target),
                   default=None)
        if best is None or manhattan_distance((position[0] + best[0], position[1] + best[1]), target) \
                >= manhattan_distance(position, target):
            return Action.STAY
        return best

    def predict(self, state, partner_index, depth):
        """The partner's next move toward its recognized target."""
        player = state.players[partner_index]
        held = held_item(player)
        # In the imagined future the partner may have picked something up or dropped it;
        # then the old target no longer applies, so take the nearest new candidate.
        if held == self.target_held:
            target = self.target
        else:
            nearest = self.nearest_all(player.position, self.candidate_targets(state, held))
            target = nearest[0] if nearest else None
        return self.step_toward(player, target)

    # ---- step 4: the set of plausible first moves (used by the convention) -------------------

    def possible_moves(self, state, partner_index):
        """Every first move the partner might make: one per plausible target if ambiguous."""
        player = state.players[partner_index]
        targets = self.plausible if self.ambiguous else [self.target]
        moves = {self.step_toward(player, t) for t in targets}
        return moves or {Action.STAY}
