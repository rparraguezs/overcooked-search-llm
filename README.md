# Cooperative Search Agent + LLM in Overcooked-AI

CIS 579 Artificial Intelligence, Fall 2026, University of Michigan-Dearborn
Team: Feride Skender, Roberto Parraguez

Two chefs share one kitchen and one score in [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai).
We build them with search and GPT, with no training, in three versions:

| Version | What it adds |
|---|---|
| **v1** | Search chefs: each picks a job with rules and plans its moves with search (BFS, DLS, IDS, A*, greedy best-first) |
| **v2** | Coordination rules: predicting the partner's goal and "chef 0 goes first" |
| **v3** | Hybrid chef: GPT picks the next job and A* plans the moves |

## Setup

Requires Python **3.10** and [uv](https://docs.astral.sh/uv/getting-started/installation/).
If you received a zip, unzip it, open a terminal in the project folder and skip the first two lines.

**macOS / Linux**

```bash
git clone https://github.com/rparraguezs/overcooked-search-llm.git
cd overcooked-search-llm
uv python install 3.10
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
git config --global core.longpaths true
git clone https://github.com/rparraguezs/overcooked-search-llm.git
cd overcooked-search-llm
uv python install 3.10
uv venv --python 3.10 .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
copy .env.example .env
```

To use GPT, put your `OPENAI_API_KEY` in `.env`. Without a key, add `FAKE_GPT=1` before a
command to use a simulated chooser instead.

Check the install with `python scripts/smoke_test.py`; the last line should be `Smoke test passed.`

## Run

```bash
python scripts/play_agents.py --partner recognize --convention                      # v2, two search chefs
python scripts/play_agents.py --team search+hybrid --partner recognize --convention  # v3 (uses GPT)
python scripts/run_experiments.py --repeats 10                                       # all results in the report
```

Options of `play_agents.py`:

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--layout` | `cramped_room`, `forced_coordination` | `cramped_room` | Kitchen to play in |
| `--team` | 6 teams, see below | `search+search` | Who plays (chef 0 + chef 1). Teams that call GPT need `.env` (see Setup) |
| | `search+search` | | Two search agents (v1 / v2) |
| | `search+llm` | | Chef 0 = search agent, chef 1 = move-level LLM (GPT picks a move every step) |
| | `llm+llm` | | Two move-level LLM chefs |
| | `search+hybrid-test` | | Chef 0 = search agent, chef 1 = hybrid agent with the fake chooser `FirstFeasibleChooser` (no GPT, free; should play like `search+search`) |
| | `search+hybrid` | | Chef 0 = search agent, chef 1 = hybrid agent: GPT chooses the HLA, A* refines it (v3) |
| | `hybrid+hybrid` | | Two hybrid agents, each with its own GPT chooser (v3) |
| `--algo0`, `--algo1` | `bfs`, `dls`, `ids`, `astar`, `greedy` | `astar` | Search algorithm of chef 0 / chef 1 (ignored for an LLM chef) |
| `--partner` | `stay`, `continue`, `recognize` | `stay` | How each search agent predicts the other chef inside its search. `recognize` = plan recognition (v2) |
| `--convention` | flag | off | Apply the convention "lowest index wins ties" inside each search |
| `--llm-model` | model name | `OPENAI_MODEL` in `.env` | LLM model, for LLM and hybrid teams only |
| `--horizon` | number | `200` | Time steps to play |
| `--gif` | file path | none (no GIF) | Save the game as an animated GIF |

Run `python scripts/explain_options.py` for a full explanation of each option.

`run_experiments.py` writes one row per game to `results/experiments.csv`, the data behind the
report. Teams with GPT cost money; `--no-gpt` runs only the free teams.

## Results

Mean score over 10 games (one soup = 20 points), Cramped Room / Forced Coordination. Details are
in the report.

| Team | v1 | v2 | v3 |
|---|---|---|---|
| Search + Search | 20 / 120 | 120 / 120 | 120 / 120 |
| Search + LLM → Search + Hybrid (v3) | 4 / 0 | 38 / 0 | 120 / 128 |
| LLM + LLM → Hybrid + Hybrid (v3) | 0 / 0 | 0 / 0 | 118 / 106 |

## How our code interacts with Overcooked-AI

We **never modify Overcooked-AI**. It is installed as a library inside `.venv`
(`.venv/.../site-packages/overcooked_ai_py/`), and our code **imports** it, the same way an
application uses an SDK without changing the system behind it.

| Part | Location | Changed by |
|---|---|---|
| The game: rules, layouts, simulator | `overcooked_ai_py` (installed in `.venv`) | Nobody, read-only |
| Search agents, HLAs | `src/agents/` | Us |
| LLM partner, hybrid agent, GPT chooser | `src/llm/` | Us |
| Experiment runner and results | `scripts/run_experiments.py`, `results/` | Us |

## Code

```
scripts/play_agents.py        play one game
scripts/run_experiments.py    run all experiments into results/experiments.csv
src/agents/search.py          search algorithms, jobs and job rules
src/agents/search_agent.py    search chef
src/agents/partner_models.py  partner prediction (v2)
src/agents/hla.py             high-level actions (v3)
src/llm/llm_partner.py        move-level LLM chef
src/llm/llm_job_agent.py      hybrid chef
src/llm/job_chooser.py        GPT job chooser
```
