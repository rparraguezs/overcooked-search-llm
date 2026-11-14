"""SearchAgent: an Overcooked-AI player driven by Feride's search code (src/agents/search.py).

Step 1 of PLAN_GAME_SIDE.md. Template only: the methods are empty on purpose and get
filled in step by step.

Inherited from overcooked_ai_py.agents.agent.Agent (do not rewrite these):
    set_agent_index(i)  -> stores self.agent_index (0 or 1); called by AgentPair
    set_mdp(mdp)        -> stores self.mdp (layout + rules); called by OvercookedEnv before play
"""

from overcooked_ai_py.agents.agent import Agent


class SearchAgent(Agent):
    """One chef that picks a job and plans its moves with a search algorithm."""

    def __init__(self):
        # TODO (Step 1a): decide which settings stay fixed for the whole game and receive
        # them here. Remember that agent_index and mdp are given later by Overcooked.
        super().__init__()   # the base class calls self.reset()

    def reset(self):
        """Called between episodes. Clear anything that belongs to one game only."""
        # TODO (Step 1d): decide what per-episode memory this agent keeps.
        pass

    def action(self, state):
        """Called by the game every time step.

        Receives the current OvercookedState.
        Must return (action, info_dict), where action is one of Action.ALL_ACTIONS.
        """
        # TODO (Step 1b): job -> search -> first move.
        # TODO (Step 1c): what to return when the search finds no plan.
        # TODO (Step 1e): what to record in info_dict.
        raise NotImplementedError("SearchAgent.action is not written yet")
