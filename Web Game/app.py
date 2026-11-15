"""Web version of scripts/play_agents.py (Streamlit). Isolated: it only imports the project's code.

Run from this folder (Streamlit reads .streamlit/config.toml from the current directory):
    cd "Web Game"
    streamlit run app.py
"""

import argparse
import contextlib
import io
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # project root, wherever the app is launched from
sys.path.insert(0, str(ROOT))
from scripts import play_agents as pa              # noqa: E402  (reuse the CLI's functions)
from overcooked_ai_py.mdp.actions import Action    # noqa: E402

SHORT = {"stay": "·", "interact": "I"}             # compact action symbols for the log


def run_game(args):
    """Play one game with play_agents.py's own functions; return the result as a dict."""
    try:
        team = pa.build_team(args)
    except SystemExit as e:                         # LLM teams are not available yet
        return {"error": str(e)}
    start = time.perf_counter()
    traj = pa.play(args, team)
    wall = time.perf_counter() - start

    user_gif = args.gif
    args.gif = str(Path(tempfile.mkdtemp()) / "game.gif")
    with contextlib.redirect_stdout(io.StringIO()):  # save_gif prints a line; keep the console quiet
        pa.save_gif(args, traj)
    if user_gif:                                     # optional extra copy (relative to the project root)
        target = Path(user_gif) if Path(user_gif).is_absolute() else ROOT / user_gif
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.gif, target)

    infos = [step["agent_infos"] for step in traj["ep_infos"][0]]
    score = int(traj["ep_returns"][0])
    return {"log": compact_log(traj), "gif": args.gif, "score": score, "soups": score // 20,
            "nodes": [sum(i[c]["nodes"] for i in infos) for c in (0, 1)],
            "search_time": sum(i[c]["time"] for i in infos for c in (0, 1)), "wall_time": wall}


def compact_log(traj):
    """One short line per step: t | chef 0 move, nodes | chef 1 move, nodes | score (fits the column)."""
    lines, score = ["  t | chef 0    | chef 1    | score"], 0
    for t, (a0, a1) in enumerate(traj["ep_actions"][0]):
        info = traj["ep_infos"][0][t]["agent_infos"]
        reward = traj["ep_rewards"][0][t]
        score += reward
        moves = [SHORT.get(Action.to_char(a), Action.to_char(a)) for a in (a0, a1)]
        note = "  +20" if reward else ""
        lines.append(f"{t:3d} | {moves[0]} {info[0]['nodes']:5d} n | "
                     f"{moves[1]} {info[1]['nodes']:5d} n | {score:3d}{note}")
    return "\n".join(lines)


# ---- Page ------------------------------------------------------------------------------------
st.set_page_config(page_title="Overcooked-AI · Search Agents", layout="wide")
st.title("Cooperative Search Agents in Overcooked-AI")
st.caption("CIS 579 · Final project")

with st.expander("Help"):
    st.info("Details of every option: `python scripts/explain_options.py [option]`")
    st.markdown((ROOT / "README.md").read_text(encoding="utf-8"))

# ---- Game setup bar: one widget per play_agents.py option --------------------------------------
cols = st.columns([1.3, 1.2, 0.9, 0.9, 1.1, 0.8, 1.1, 1.3, 1.0, 0.6, 0.6], vertical_alignment="bottom")
layout = cols[0].selectbox("layout", pa.LAYOUTS)
team = cols[1].selectbox("team", pa.TEAMS)
algo0 = cols[2].selectbox("algo0", pa.ALGORITHM_NAMES, index=pa.ALGORITHM_NAMES.index("astar"))
algo1 = cols[3].selectbox("algo1", pa.ALGORITHM_NAMES, index=pa.ALGORITHM_NAMES.index("astar"))
partner = cols[4].selectbox("partner", pa.PARTNER_MODEL_NAMES,
                            index=pa.PARTNER_MODEL_NAMES.index("recognize"))
horizon = cols[5].number_input("horizon", min_value=10, value=200, step=10)
llm_model = cols[6].text_input("llm-model", disabled="llm" not in team, placeholder="from .env")
gif = cols[7].text_input("gif (save copy)", placeholder="results/game.gif")
convention = cols[8].checkbox("convention")
play = cols[9].button("Play", type="primary")
if cols[10].button("Exit"):
    st.write("Server stopped.")
    os._exit(0)

if play:
    args = argparse.Namespace(layout=layout, team=team, algo0=algo0, algo1=algo1, partner=partner,
                              convention=convention, llm_model=llm_model or None,
                              horizon=int(horizon), gif=gif or None)
    with st.spinner("Playing..."):
        st.session_state.result = run_game(args)

# ---- Body: game log | episode | results --------------------------------------------------------
result = st.session_state.get("result")
if result and "error" in result:
    st.error(result["error"])
    result = None

log_col, gif_col, res_col = st.columns([1.2, 1.2, 0.7])
log_col.subheader("Game log")
gif_col.subheader("Episode")
res_col.subheader("Results")
if result:
    log_col.code(result["log"], language=None, height=480, wrap_lines=True)
    gif_col.image(result["gif"])
    res_col.markdown(f"""
| Metric | Value |
|---|---:|
| Score | **{result['score']}** |
| Soups delivered | {result['soups']} |
| Nodes expanded (chef 0) | {result['nodes'][0]:,} |
| Nodes expanded (chef 1) | {result['nodes'][1]:,} |
| Search time | {result['search_time']:.2f} s |
| Execution time | {result['wall_time']:.2f} s |
""")
    res_col.caption("Table 1. Metrics for one episode.")
else:
    log_col.caption("Press Play to run an episode.")
