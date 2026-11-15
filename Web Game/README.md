# Web Game

A small Streamlit page for playing one Overcooked-AI game in the browser. It is a web front end for
`scripts/play_agents.py`: it imports that script's functions (`build_team`, `play`, `save_gif`) and
does not change any project code. Deleting this folder leaves the project exactly as it was.

## Install (once)

With the project's Python 3.10 venv activated, from the project root:

```powershell
pip install -r "Web Game/requirements.txt"
```

## Run

Run it from inside this folder, because Streamlit only reads `.streamlit/config.toml` (the academic
theme) from the current directory:

```powershell
cd "Web Game"
streamlit run app.py
```

The browser opens at http://localhost:8501. **Exit** stops the server.

## The page

| Area | What it shows |
|---|---|
| Setup bar | Every `play_agents.py` option: layout, team, algo0, algo1, partner, horizon, llm-model, gif, convention |
| Game log | One line per step: `t | chef 0 move, nodes | chef 1 move, nodes | score`. Moves: ↑ ↓ ← →, `·` stay, `I` interact |
| Episode | The animated GIF of the game. "gif (save copy)" also saves it there (relative to the project root) |
| Results | Score, soups delivered, nodes expanded per chef, search time, execution time |
| Help | The project's README.md, read live |

The LLM teams (`search+llm`, `llm+llm`) show "not available yet" until the LLM agent exists.
