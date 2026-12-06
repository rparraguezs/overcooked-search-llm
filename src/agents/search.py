from dataclasses import dataclass
from collections import deque
from overcooked_ai_py.mdp.actions import Action, Direction 
from typing import Callable
import heapq


#Planning for Overcooked parts
MAX_INGREDIENTS = 3

NEIGHBOR_STEPS = [(0, 1), (0, -1), (1, 0), (-1, 0)]

#Two states that differ in the timestep count as the same search node
class StateKey:

    __slots__ = ("state", "_hash")

    def __init__(self, state):
        self.state = state
        self._hash = hash(state)

    def __eq__(self, other):
        if not isinstance(other, StateKey):
            return False
        return self.state.time_independent_equal(other.state)

    def __hash__(self):
        return self._hash

    def __repr__(self):
         return f"StateKey(positions={[p.position for p in self.state.players]})"   

    @dataclass
    class Ingredients:
        items: list = None

        def __post_init__(self):

            if self.items is None:
                    self.items = []

            if len(self.items) > MAX_INGREDIENTS:
                raise ValueError(f"Too many ingredients: {len(self.items)} (max allowed: {MAX_INGREDIENTS})")
            self.items = tuple(self.items)  # Convert to tuple to ensure immutability and hashability   

    @dataclass
    class SearchResult:
        plan: list = None
        found: bool = False

        nodeExpanded: int = 0
        depthLimit: int = 25

def bfs(start, successors, is_goal, key=None, max_nodes=5000, depthLimit=25, **_):
    if key is None:
        key = StateKey

    if is_goal(start,0):
        return StateKey.SearchResult(plan=[], found=True, nodeExpanded=0)
    frontier = deque([(start, 0, 0)])
    visited = {key(start)}
    parent = {key(start): None}
    action = {key(start): None}
    nodeExpanded = 0

    while frontier:
        if nodeExpanded >= max_nodes:
            break

        current, depth, reward = frontier.popleft()
        if depth >= depthLimit:
            continue
        nodeExpanded += 1

        for successor_action, successor, step_reward in successors(current):
            successor_key = key(successor)
            if successor_key in visited:
                continue

            visited.add(successor_key)
            parent[successor_key] = key(current)
            action[successor_key] = successor_action

            if is_goal(successor, reward + step_reward):
                plan = []
                current_key = successor_key
                while action[current_key] is not None:
                    plan.append(action[current_key])
                    current_key = parent[current_key]
                return StateKey.SearchResult(plan=list(reversed(plan)), found=True, nodeExpanded=nodeExpanded)

            frontier.append((successor, depth + 1, reward + step_reward))

    return StateKey.SearchResult(plan=[], found=False, nodeExpanded=nodeExpanded, depthLimit=depthLimit)

def dls(start, successors, is_goal, key=None, max_nodes=5000, depthLimit=25, **_):
    if key is None:
        key = StateKey

    if is_goal(start, 0):
        return StateKey.SearchResult(plan=[], found=True, nodeExpanded=0)

    frontier = [(start, 0, 0)]
    best_depth = {key(start): 0}
    parent = {key(start): None}
    action = {key(start): None}
    nodeExpanded = 0

    while frontier:
        if nodeExpanded >= max_nodes:
            break

        current, depth, reward = frontier.pop()
        if depth >= depthLimit:
            continue
        nodeExpanded += 1

        for successor_action, successor, step_reward in successors(current):
            successor_key = key(successor)
            if successor_key in best_depth and best_depth[successor_key] <= depth + 1:
                continue

            best_depth[successor_key] = depth + 1
            parent[successor_key] = key(current)
            action[successor_key] = successor_action

            if is_goal(successor, reward + step_reward):
                plan = []
                current_key = successor_key
                while action[current_key] is not None:
                    plan.append(action[current_key])
                    current_key = parent[current_key]
                return StateKey.SearchResult(plan=list(reversed(plan)), found=True, nodeExpanded=nodeExpanded)

            frontier.append((successor, depth + 1, reward + step_reward))

    return StateKey.SearchResult(plan=[], found=False, nodeExpanded=nodeExpanded, depthLimit=depthLimit)

def best_first_search(start, successors, is_goal, heuristic, key=None, max_nodes=5000, use_depth=True, **_):
    if key is None:
        key = StateKey

    counter = 0                          
    frontier = [(heuristic(start), counter, start, 0, 0)]
    best_depth = {key(start): 0}
    parent = {key(start): None}
    action = {key(start): None}
    nodeExpanded = 0

    while frontier:
        if nodeExpanded >= max_nodes:
            break

        _, _, current, depth, reward = heapq.heappop(frontier)
        current_key = key(current)
        if best_depth[current_key] < depth:
            continue                    

        if is_goal(current, reward):     
            plan = []
            while action[current_key] is not None:
                plan.append(action[current_key])
                current_key = parent[current_key]
            return StateKey.SearchResult(plan=list(reversed(plan)), found=True, nodeExpanded=nodeExpanded)
        nodeExpanded += 1

        for successor_action, successor, step_reward in successors(current):
            successor_key = key(successor)
            if successor_key in best_depth and best_depth[successor_key] <= depth + 1:
                continue

            best_depth[successor_key] = depth + 1
            parent[successor_key] = current_key
            action[successor_key] = successor_action

            h = heuristic(successor)
            priority = depth + 1 + h if use_depth else h
            counter += 1
            heapq.heappush(frontier, (priority, counter, successor, depth + 1, reward + step_reward))

    return StateKey.SearchResult(plan=[], found=False, nodeExpanded=nodeExpanded)

def astar_search(start, successors, is_goal, heuristic, key=None, max_nodes=5000, **_):
    return best_first_search(start, successors, is_goal, heuristic, key, max_nodes, use_depth=True)

def greedy_search(start, successors, is_goal, heuristic, key=None, max_nodes=5000, **_):
    return best_first_search(start, successors, is_goal, heuristic, key, max_nodes, use_depth=False)

def ids(start, successors, is_goal, key=None, max_nodes=5000, depthLimit=25, **_):
    total = 0
    for limit in range(1, depthLimit + 1):
        result = dls(start, successors, is_goal, key=key,
                     max_nodes=max_nodes - total, depthLimit=limit)
        total += result.nodeExpanded
        if result.found:
            result.nodeExpanded = total
            return result
        if total >= max_nodes:
            break
    return StateKey.SearchResult(plan=[], found=False, nodeExpanded=total, depthLimit=depthLimit)
 
ALGORITHMS = {
    "bfs": bfs,
    "dls": dls,
    "ids": ids,
    "astar": astar_search,
    "greedy": greedy_search,
}


#Planning partner moves
#A partner predicts other chef's move in search

class StayPartner:

    def reset(self):
        pass

    def observe(self, state, partner_index):
        pass

    def predict(self, state, partner_index, depth):
        return Action.STAY


class ContinuePartner:

    def __init__(self, steps=2):
        self.steps = steps
        self.reset()

    def reset(self):
        self.last_action = Action.STAY
        self.last_position = None

    def observe(self, state, partner_index):
        position = state.players[partner_index].position
        if self.last_position is not None:
            delta = (position[0] - self.last_position[0], position[1] - self.last_position[1])
            self.last_action = delta if delta in Direction.ALL_DIRECTIONS else Action.STAY
        self.last_position = position

    def predict(self, state, partner_index, depth):
        return self.last_action if depth < self.steps else Action.STAY

PARTNER_MODELS = {"stay": StayPartner, "continue": ContinuePartner}

#Planning kitchen

#The floor tiles next to `tile`. kitchen.terrain_mtx is Overcooked's kitchen map (" " = floor).
def floor_neighbors(kitchen, tile):
    kitchen_map = kitchen.terrain_mtx               
    x, y = tile
    neighbors = []
    for dx, dy in NEIGHBOR_STEPS:
        nx, ny = x + dx, y + dy
        if 0 <= ny < len(kitchen_map) and 0 <= nx < len(kitchen_map[0]) and kitchen_map[ny][nx] == " ":
            neighbors.append((nx, ny))
    return neighbors

#Every floor tile a chef can walk to from start_tile
def walkable_area(kitchen, start_tile):
    queue = [start_tile]
    visited = {start_tile}
    while queue:
        current = queue.pop(0)
        for neighbor in floor_neighbors(kitchen, current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return visited


#Returns true if the chef standing in area can face and use tile
def is_usable(tile, area):
    return any((tile[0] + dx, tile[1] + dy) in area for dx, dy in NEIGHBOR_STEPS)

#Onion, dish, soup or None for empty hands
def held_item(player):
    return player.held_object.name if player.held_object is not None else None

def pot_state(state, pot_position):
    soup = state.objects.get(pot_position)

    if soup is None:
        return 0, "empty"
    n = len(soup.ingredients)
    if soup.is_ready:
        return n, "ready"
    if soup.is_cooking:
            return n, "cooking"
    return n, "full_idle" if n >= MAX_INGREDIENTS else "filling"

def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def front_tile(player):
    return (player.position[0] + player.orientation[0], player.position[1] + player.orientation[1])

#Chef next actions - jobs
# A job is what one search tries to finish, for example: get onion

@dataclass
class NextAction:
    name:str
    targets:frozenset
    is_goal: Callable
    heuristic:Callable

#heuristic for our chef, to the nearest target
def distance_heuristic(our_chef, targets):
    targets = list(targets)
 
    def h(state):
        if not targets:
            return 0
        position = state.players[our_chef].position
        return min(manhattan_distance(position, tile) for tile in targets)
    return h

#Done when our chef holds item "onion", "dish" or "soup"
def job_pickup(our_chef, item, sources):
    return NextAction(f"get_{item}", frozenset(sources),
                      lambda s, r: held_item(s.players[our_chef]) == item,
                      distance_heuristic(our_chef, sources))

#Done when our hands are empty and the pots hold more onions than at the start
#Dropping the onion on a counter doesn't count
def job_put_onion_in_pot(root, kitchen, our_chef, pots):

    pot_locations = kitchen.get_pot_locations()
 
    def total(s):
        return sum(len(s.objects[p].ingredients) for p in pot_locations if p in s.objects)
 
    start_total = total(root)
    return NextAction("put_onion_in_pot", frozenset(pots),
                      lambda s, r: held_item(s.players[our_chef]) is None and total(s) > start_total,
                      distance_heuristic(our_chef, pots))

def job_start_cooking(root, kitchen, our_chef, pots):
    pot_locations = kitchen.get_pot_locations()
 
    def n_cooking(s):
        return sum(1 for p in pot_locations if pot_state(s, p)[1] in ("cooking", "ready"))
 
    start_n = n_cooking(root)
    return NextAction("start_cooking", frozenset(pots),
                      lambda s, r: n_cooking(s) > start_n,
                      distance_heuristic(our_chef, pots))
 
def job_deliver(our_chef, serving):
    return NextAction("deliver", frozenset(serving),
                      lambda s, r: r > 0,
                      distance_heuristic(our_chef, serving))
 
def job_place_on_counter(root, our_chef, counters):
    counters = frozenset(counters)
 
    def n_items(s):
        return sum(1 for c in counters if c in s.objects)
 
    start_n = n_items(root)
    return NextAction("place_on_counter", counters,
                      lambda s, r: held_item(s.players[our_chef]) is None and n_items(s) > start_n,
                      distance_heuristic(our_chef, counters))
 
def job_wait_by(our_chef, pots):
    pots = frozenset(pots)
    base = distance_heuristic(our_chef, pots)
    return NextAction("wait_by_pot", pots,
                      lambda s, r: front_tile(s.players[our_chef]) in pots,
                      lambda s: max(0, base(s) - 1))

def job_wait():
    return NextAction("wait", frozenset(), lambda s, r: True, lambda s: 0)
 
def job_idle(state, kitchen, our_chef, my_region):
    busy = set(kitchen.get_pot_locations()) | set(kitchen.get_serving_locations())
    in_the_way = {t for t in my_region if any(is_usable(b, {t}) for b in busy)}
    free = my_region - in_the_way
    if state.players[our_chef].position not in in_the_way or not free:
        return job_wait()
    return NextAction("step_aside", frozenset(),
                      lambda s, r: s.players[our_chef].position in free,
                      lambda s: 0 if s.players[our_chef].position in free else 1)
 
def job_blocked(state, kitchen, our_chef, task):
    if not task.targets:
        return False
    partner_position = state.players[1 - our_chef].position
    region = walkable_area(kitchen, state.players[our_chef].position)
    access = {t for t in region if any(is_usable(target, {t}) for target in task.targets)}
    return bool(access) and access <= {partner_position}
  
def choose_subtask(state, kitchen, our_chef):
    #Pick our chef's next job. Rules are checked in order. the first that applies wins.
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
    # Counter onions only count if this chef can reach a pot (stops the take-back loop in forced_coordination)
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
 
    #Empty hands. start a full pot, else get a dish for a cooking soup, else get an onion
    if held is None:
        full_idle = {p for p in my_pots if pots[p][1] == "full_idle"}
        if full_idle:
            return job_start_cooking(state, kitchen, our_chef, full_idle)
        if soup_on_the_way and not dish_taken and dish_sources:
            return job_pickup(our_chef, "dish", dish_sources)
        if pot_needs_onion and onion_sources:
            job = job_pickup(our_chef, "onion", onion_sources)
            # No pot on our side: the onion must come from a dispenser, not the one waiting on the counter
            if not my_pots:
                dispensers = set(kitchen.get_onion_dispenser_locations())
                job.is_goal = lambda s, r: (held_item(s.players[our_chef]) == "onion"
                                            and front_tile(s.players[our_chef]) in dispensers)
            return job
        return job_idle(state, kitchen, our_chef, my_region)
 
    #Holding an onion. into a pot that needs one, else hand it over or put it down
    if held == "onion":
        needy = {p for p in my_pots if pots[p][1] in ("empty", "filling")}
        if needy:
            return job_put_onion_in_pot(state, kitchen, our_chef, needy)
        if handoff:
            return job_place_on_counter(state, our_chef, handoff)
        if empty_counters and soup_on_the_way:
            return job_place_on_counter(state, our_chef, empty_counters)
        return job_idle(state, kitchen, our_chef, my_region)
 
    #Holding a dish. pick up a ready soup, else wait by the cooking pot, else hand it over
    if held == "dish":
        ready = {p for p in my_pots if pots[p][1] == "ready"}
        if ready:
            return job_pickup(our_chef, "soup", ready)
        cooking = {p for p in my_pots if pots[p][1] == "cooking"}
        if cooking:
            return job_wait_by(our_chef, cooking)
        if handoff:
            return job_place_on_counter(state, our_chef, handoff)
        return job_idle(state, kitchen, our_chef, my_region)
 
    #Holding a soup. deliver it, else hand it over
    if held == "soup":
        if serving:
            return job_deliver(our_chef, serving)
        if handoff:
            return job_place_on_counter(state, our_chef, handoff)
        return job_idle(state, kitchen, our_chef, my_region)
 
    return job_idle(state, kitchen, our_chef, my_region)

def main():
    import argparse
    import time
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
 
    parser = argparse.ArgumentParser(description="Check the search parts on one kitchen.")
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--max-nodes", type=int, default=5000)
    parser.add_argument("--depth-limit", type=int, default=25)
    args = parser.parse_args()
 
    kitchen = OvercookedGridworld.from_layout_name(args.layout)
    state = kitchen.get_standard_start_state()
    print(f"Layout: {args.layout}")
    print(kitchen.state_string(state))
 
    for our_chef in (0, 1):
        chef = state.players[our_chef]
        area = walkable_area(kitchen, chef.position)
        task = choose_subtask(state, kitchen, our_chef)
        print(f"\nChef {our_chef}: at {chef.position}, holding {held_item(chef)}, "
              f"can walk on {len(area)} tiles")
        print(f"  job: {task.name}   targets: {sorted(task.targets)}")
        if task.name == "wait":
            continue
 
        #Our chef tries its 6 moves, the partner stands still, Overcooked gives the next state
        def successors(s, our_chef=our_chef):
            for a in Action.ALL_ACTIONS:
                joint = (a, Action.STAY) if our_chef == 0 else (Action.STAY, a)
                nxt, info = kitchen.get_state_transition(s, joint)
                yield a, nxt, sum(info["sparse_reward_by_agent"])   # team reward
 
        for name, search in ALGORITHMS.items():
            start_time = time.perf_counter()
            result = search(state, successors, task.is_goal, heuristic=task.heuristic,
                            max_nodes=args.max_nodes, depthLimit=args.depth_limit)
            ms = (time.perf_counter() - start_time) * 1000
            print(f"  {name}: found={result.found}, moves={len(result.plan or [])}, "
                  f"nodes={result.nodeExpanded}, time={ms:.1f} ms")
 
if __name__ == "__main__":
    main()