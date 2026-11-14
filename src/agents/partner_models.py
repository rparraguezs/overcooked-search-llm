"""Partner models for SearchAgent (Step 3 of PLAN_GAME_SIDE.md).

A partner model predicts the other chef's move inside our search. It has the same interface
as Feride's models in src/agents/search.py (StayPartner, ContinuePartner):
    reset()                              -> forget everything (new game)
    observe(state, partner_index)        -> look at the REAL state once per step
    predict(state, partner_index, depth) -> the partner's move in an (imagined) state

PlanRecognitionPartner implements plan recognition (AIMA 4th ed., Section 18.1.4): infer the
partner's goal from what we can observe, then predict that it keeps moving toward that goal.
    1. The held item gives the candidate targets (e.g. holding an onion -> a pot).
    2. Comparing the partner's distance to each target in the previous and current step
       picks the target it is heading to (the distance got smaller).
    3. Prediction: one step toward that target; when next to it, turn to face it, then INTERACT.
"""

from overcooked_ai_py.mdp.actions import Action, Direction

from src.agents.search import manhattan_distance, held_item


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

    # ---- step 1: candidate targets from the held item ---------------------------------------

    def candidate_targets(self, held):
        """Tiles the partner may be heading to, given what it holds (Game Rules in README)."""
        k = self.kitchen
        if held is None:      # empty hands: get an onion, get a dish, or start a full pot
            return (k.get_onion_dispenser_locations() + k.get_dish_dispenser_locations()
                    + k.get_pot_locations())
        if held in ("onion", "dish"):   # onion -> into a pot; dish -> collect a soup from a pot
            return k.get_pot_locations()
        if held == "soup":              # deliver it
            return k.get_serving_locations()
        return []

    def nearest(self, position, targets):
        return min(targets, key=lambda t: manhattan_distance(position, t)) if targets else None

    # ---- step 2: recognize the target from real observations --------------------------------

    def observe(self, state, partner_index):
        """Called once per real step: update the belief about the partner's target."""
        player = state.players[partner_index]
        position, held = player.position, held_item(player)
        targets = self.candidate_targets(held)

        moved = self.previous_position is not None and position != self.previous_position
        if moved:
            # Targets the partner got closer to since the previous step.
            closer = [t for t in targets
                      if manhattan_distance(position, t) < manhattan_distance(self.previous_position, t)]
            self.target = self.nearest(position, closer) if closer else self.nearest(position, targets)
        elif self.target not in targets or held != self.target_held:
            # Did not move (turned, interacted, stayed) and the old belief no longer fits.
            self.target = self.nearest(position, targets)

        self.target_held = held
        self.previous_position = position

    # ---- step 3: predict the partner's move in any (imagined) state --------------------------

    def predict(self, state, partner_index, depth):
        """The partner's next move: toward its recognized target, then face it and INTERACT."""
        player = state.players[partner_index]
        position, held = player.position, held_item(player)

        # In the imagined future the partner may have picked something up or dropped it;
        # then the old target no longer applies, so take the nearest new candidate.
        target = self.target if held == self.target_held else \
            self.nearest(position, self.candidate_targets(held))
        if target is None:
            return Action.STAY

        dx, dy = target[0] - position[0], target[1] - position[1]
        if abs(dx) + abs(dy) == 1:                 # next to the target
            facing = (dx, dy)
            return Action.INTERACT if player.orientation == facing else facing   # turn, then use

        # One step that reduces the distance to the target and lands on a floor tile.
        options = [d for d in Direction.ALL_DIRECTIONS
                   if (position[0] + d[0], position[1] + d[1]) in self.floor]
        best = min(options, key=lambda d: manhattan_distance((position[0] + d[0], position[1] + d[1]), target),
                   default=None)
        if best is None or manhattan_distance((position[0] + best[0], position[1] + best[1]), target) \
                >= manhattan_distance(position, target):
            return Action.STAY
        return best
