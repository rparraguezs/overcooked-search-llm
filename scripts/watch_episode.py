"""Play one Overcooked-AI episode and save it as an animated GIF.

Usage:
    python scripts/watch_episode.py
    python scripts/watch_episode.py --layout cramped_room --horizon 200 --fps 8
    python scripts/watch_episode.py --out results/my_run.gif

Rendering uses Overcooked-AI's own StateVisualizer. The top bar (HUD) shows the
time step, the current orders and the team score.

Today both players are RandomAgents. To watch our own agents, replace them in
build_team() with any class that inherits from overcooked_ai_py.agents.agent.Agent
(see "How our code interacts with Overcooked-AI" in the README).
"""

import argparse
import os
import sys
from pathlib import Path

# Make the project root importable, so `from src.agents... import ...` works when this
# script is run as `python scripts/watch_episode.py` from the project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Render off-screen: no window is opened, so this also works over SSH or in CI.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from overcooked_ai_py.agents.agent import AgentPair, RandomAgent  # noqa: E402
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv  # noqa: E402
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld  # noqa: E402
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer  # noqa: E402

PROJECT_LAYOUTS = ["forced_coordination", "cramped_room"]


def build_team() -> AgentPair:
    """The two players. Swap these for our search agent and/or LLM partner later."""
    return AgentPair(RandomAgent(all_actions=True), RandomAgent(all_actions=True))


def surface_to_image(surface: pygame.Surface) -> Image.Image:
    raw = pygame.image.tostring(surface, "RGB")
    return Image.frombytes("RGB", surface.get_size(), raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", default="forced_coordination",
                        help=f"layout name (project layouts: {', '.join(PROJECT_LAYOUTS)})")
    parser.add_argument("--horizon", type=int, default=200, help="time steps to play (default 200)")
    parser.add_argument("--fps", type=int, default=8, help="GIF playback speed in frames per second (default 8)")
    parser.add_argument("--out", default=None, help="output GIF path (default results/<layout>.gif)")
    args = parser.parse_args()

    out_path = Path(args.out or f"results/{args.layout}.gif")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mdp = OvercookedGridworld.from_layout_name(args.layout)
    env = OvercookedEnv.from_mdp(mdp, horizon=args.horizon, info_level=0)
    trajectories = env.get_rollouts(build_team(), num_games=1, info=False)

    states = trajectories["ep_states"][0]
    hud = StateVisualizer.default_hud_data_from_trajectories(trajectories)
    visualizer = StateVisualizer()

    pygame.init()
    frames = [surface_to_image(visualizer.render_state(s, grid=mdp.terrain_mtx, hud_data=h))
              for s, h in zip(states, hud)]

    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / args.fps), loop=0)
    score = trajectories["ep_returns"][0]
    print(f"Saved {len(frames)} frames to {out_path} (layout={args.layout}, team score={score})")


if __name__ == "__main__":
    main()
