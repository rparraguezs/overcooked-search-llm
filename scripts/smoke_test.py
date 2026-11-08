"""Level-0 smoke test: checks that Overcooked-AI is installed and both project layouts run.

Usage:
    python scripts/smoke_test.py

Expected: both layouts load, two random agents play one short episode each,
and the simulator can predict a next state without changing the current one
(the property our search agent depends on). Random agents usually score 0.
"""

from overcooked_ai_py.agents.agent import AgentPair, RandomAgent
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

LAYOUTS = ["forced_coordination", "cramped_room"]  # Carroll et al. (2019), Fig. 3
HORIZON = 400  # time steps per episode


def check_layout(name: str) -> None:
    mdp = OvercookedGridworld.from_layout_name(name)
    env = OvercookedEnv.from_mdp(mdp, horizon=HORIZON, info_level=0)

    print(f"\n=== {name} ===")
    print(mdp.state_string(mdp.get_standard_start_state()))

    # 1) Play one episode with two random agents.
    pair = AgentPair(RandomAgent(all_actions=True), RandomAgent(all_actions=True))
    rollouts = env.get_rollouts(pair, num_games=1, info=False)
    print(f"Random-agent team score: {rollouts['ep_returns'][0]}")

    # 2) Simulate one joint action without touching the real state.
    start = mdp.get_standard_start_state()
    before = start.deepcopy()
    joint_action = (Action.STAY, Direction.WEST)
    nxt, _ = mdp.get_state_transition(start, joint_action)
    assert start == before, "get_state_transition changed the original state"
    print(f"Simulated step OK: player positions {[p.position for p in start.players]} "
          f"-> {[p.position for p in nxt.players]} (original state untouched)")


def main() -> None:
    print("Action set:", Action.ALL_ACTIONS)
    for name in LAYOUTS:
        check_layout(name)
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
