

from dataclasses import dataclass, field
from collections import deque


MAX_INGREDIENTS = 3

NEIGHBOR_STEPS = [(0, 1), (0, -1), (1, 0), (-1, 0)]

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


def bfs(start, successors, is_goal, key=None, max_nodes=5000, depthLimit=25):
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



    


    
         


