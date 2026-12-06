"""High-level actions (HLAs) and their preconditions (AIMA 4th ed., sections 11.1 and 11.4).
Mirrors the conditions of choose_subtask in search.py, but returns ALL applicable HLAs.
search.py is not modified."""

from src.agents.search import (held_item, job_deliver, job_idle, job_pickup, job_place_on_counter, job_start_cooking, job_wait_by,
                               walkable_area, is_usable, pot_state, job_put_onion_in_pot, front_tile)


def feasible_subtasks(state, kitchen, our_chef):
    """Return the list of HLAs (NextAction jobs) whose preconditions hold for our_chef.
    Same order as choose_subtask, so the first item is the search chef's own choice."""
    # Same kitchen facts as choose_subtask. Here we collect ALL applicable HLAs, not just the first.
    partner_chef = 1 - our_chef

    our_player, partner_player = state.players[our_chef], state.players[partner_chef]

    my_region = walkable_area(kitchen, our_player.position)
    same_area = partner_player.position in my_region
    partner_region = my_region if same_area else walkable_area(kitchen, partner_player.position)

    def reachable(tiles):
        # the tiles our chef can use from its own area
        return {t for t in tiles if is_usable(t, my_region)}

    #What is in the kitchen right now
    pots = {p: pot_state(state, p) for p in kitchen.get_pot_locations()}
    counters = set(kitchen.get_counter_locations())
    counter_items = {pos: obj.name for pos, obj in state.objects.items() if pos in counters}
    empty_counters = reachable(c for c in counters if c not in state.objects)

    #Handoff counters. empty counters both chefs can use
    handoff = set() if same_area else {c for c in empty_counters if is_usable(c, partner_region)}

    #Where our chef can get things
    my_pots = reachable(pots)
    onion_sources = reachable(kitchen.get_onion_dispenser_locations())
    # Counter onions only count if this chef can reach a pot (same as choose_subtask)
    if my_pots:
        onion_sources |= reachable(p for p, n in counter_items.items() if n == "onion")
    dish_sources = reachable(kitchen.get_dish_dispenser_locations()) | \
        reachable(p for p, n in counter_items.items() if n == "dish")
    serving = reachable(kitchen.get_serving_locations())

    soup_on_the_way = any(s in ("cooking", "ready") for _, s in pots.values())
    pot_needs_onion = any(s in ("empty", "filling") for _, s in pots.values())
    dish_taken = (any(held_item(p) in ("dish", "soup") for p in state.players)
                  or "dish" in counter_items.values())

    held = held_item(our_player)
    options = []
    # Empty hands: start a full pot, get a dish for a cooking soup, get an onion, or stay idle
    if held is None:
        full_idle = {p for p in my_pots if pots[p][1] == "full_idle"}
        if full_idle:
            options.append(job_start_cooking(state, kitchen, our_chef, full_idle))
        if soup_on_the_way and not dish_taken and dish_sources:
            options.append(job_pickup(our_chef, "dish", dish_sources))
        if pot_needs_onion and onion_sources:
            job = job_pickup(our_chef, "onion", onion_sources)
            # Same goal as choose_subtask: a chef with no pot must take its onion from a dispenser
            if not my_pots:
                dispensers = set(kitchen.get_onion_dispenser_locations())
                job.is_goal = lambda s, r: (held_item(s.players[our_chef]) == "onion"
                                            and front_tile(s.players[our_chef]) in dispensers)
            options.append(job)
        options.append(job_idle(state, kitchen, our_chef, my_region))
    # Holding an onion: into a pot, onto a counter (handoff first), or idle
    if held == "onion":
        needy = {p for p in my_pots if pots[p][1] in ("empty", "filling")}
        if needy:
            options.append(job_put_onion_in_pot(state, kitchen, our_chef, needy))
        if not needy:
            if handoff:
                options.append(job_place_on_counter(state, our_chef, handoff))
            elif empty_counters and soup_on_the_way:
                options.append(job_place_on_counter(state, our_chef, empty_counters))
        options.append(job_idle(state, kitchen, our_chef, my_region))
    # Holding a dish: pick up a ready soup, wait by a cooking pot, hand it over only if no pot is in use, or idle
    if held == "dish":
        ready = {p for p in my_pots if pots[p][1] == "ready"}
        if ready:
            options.append(job_pickup(our_chef, "soup", ready))
        cooking = {p for p in my_pots if pots[p][1] == "cooking"}
        if cooking:
            options.append(job_wait_by(our_chef, cooking))
        if handoff and not ready and not cooking:
            options.append(job_place_on_counter(state, our_chef, handoff))
        options.append(job_idle(state, kitchen, our_chef, my_region))
    # Holding a soup: deliver it; hand it over only if we can't reach a serving window
    if held == "soup":
        if serving:
            options.append(job_deliver(our_chef, serving))
        if handoff and not serving:
            options.append(job_place_on_counter(state, our_chef, handoff))
        options.append(job_idle(state, kitchen, our_chef, my_region))

    return options
