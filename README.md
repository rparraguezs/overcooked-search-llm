# Cooperative Search Agent + LLM in Overcooked-AI

CIS 579 Artificial Intelligence, Fall 2026, University of Michigan-Dearborn
Team: Feride Skender, Roberto Parraguez

Search agents and a GPT-4-family LLM play Overcooked-AI as teammates, on two layouts:
**Forced Coordination** (high coordination) and **Cramped Room** (low-coordination control).
The project is a **3-version study**; each version adds one idea on top of the previous one
(terms from AIMA 4th edition):

| Version | What it adds | AIMA concepts |
|---|---|---|
| **v1** | **Independent search agents.** Each chef is a goal-based agent: it picks a job (sub-goal) and plans its moves with search (BFS, DLS, IDS, A*, greedy). It predicts the partner with the partner model `stay` (the partner never moves) | Goal-based agents (§2.4), problem solving by search (Ch. 3) |
| **v2** | **+ Coordination rules:** plan recognition of the partner's goal (`--partner recognize`), the convention "chef 0 has priority" (`--convention`), the corrected dish rule, and the stricter own-goal test for `put_onion_in_pot` | Plan recognition and conventions (§18.1.4)\*, goal test IS-GOAL (§3.1) |
| **v3** | **+ Hybrid LLM agent:** GPT chooses a high-level action (HLA) from the ones whose preconditions hold right now, and A* refines it into moves. **Execution monitoring:** a new HLA is chosen only when the current one is done, no longer applicable, or stuck. Plus: yield (chef 1 gives way when stuck), fallback to the search chef's choice on an invalid answer, a wait rule (wait lasts until the feasible HLAs change), and the kitchen map passed to the chooser | Hierarchical planning: HLAs and refinements (§11.4), execution monitoring (§11.5.3) |

\* Plan recognition and conventions (AIMA §18.1.4) are **beyond the course syllabus**; we use
them because the v1 agents deadlock in Cramped Room without them (see
[Conflict Resolution Design](#conflict-resolution-design)).

For comparison, the study also runs a **move-level LLM partner** (`search+llm`, `llm+llm`):
GPT picks one of the six moves every step, with no search.

## What's included

| Item | What it gives you | Status |
|---|---|---|
| Setup instructions (below) | Python 3.10 + Overcooked-AI 2.0.0 + OpenAI client, with fixes for every issue we hit | ✅ Verified on Linux and Windows |
| `requirements.txt` | Pinned Overcooked-AI commit plus our dependencies (pinned versions) | ✅ |
| `scripts/smoke_test.py` | Checks the install, both layouts and the simulator used by search | ✅ |
| `scripts/watch_episode.py` | Plays one episode and saves it as a GIF (graphics) | ✅ Uses random agents |
| `src/agents/search.py` | Search algorithms (BFS, DLS, IDS, A*, greedy), partner models, jobs, `choose_subtask` (Feride) | ✅ v1 |
| `src/agents/search_agent.py` | `SearchAgent`: plugs the search code into Overcooked's `Agent` interface; optional convention (`use_convention`); stricter `put_onion_in_pot` goal check (IS-GOAL); corrected dish rule; `refine(state, job)` turns a job into one move (Roberto) | ✅ v1, v2 |
| `src/agents/partner_models.py` | `PlanRecognitionPartner`: predicts the partner by plan recognition (AIMA §18.1.4), using held item and pot status, with ambiguity handling (Roberto) | ✅ v2 |
| `src/agents/hla.py` | `feasible_subtasks`: **all** HLAs whose preconditions hold for a chef, in the same order as `choose_subtask` (so the first one is the search chef's own choice) (Roberto) | ✅ v3 |
| `src/llm/llm_job_agent.py` | `LLMJobAgent`: the hybrid agent. A chooser picks the HLA, the inherited A* refines it; execution monitoring, yield, fallback, wait rule. `FirstFeasibleChooser`: fake chooser for tests (Roberto) | ✅ v3 |
| `src/llm/job_chooser.py` | `LLMJobChooser`: GPT chooses the HLA from the feasible ones, with the kitchen map, memory of its last sub-goals, and a cache of answers. `FakeGPT` answers instead of GPT when `FAKE_GPT=1` (Feride) | ✅ v3 |
| `src/llm/llm_partner.py` | `LLMPartner`: move-level LLM. Kitchen as text (`mdp.state_string`) → GPT → one of the six actions; invalid answers played as `stay`; a repeated situation reuses its saved answer | ✅ |
| `scripts/play_agents.py` | Plays one game between two agents (6 teams), prints every step, optional GIF (Roberto) | ✅ |
| `scripts/explain_options.py` | Explains every option of `play_agents.py`: values, defaults, examples, AIMA concepts | ✅ |
| `scripts/run_experiments.py` | Runs the whole v1/v2/v3 experiment grid into one CSV (`results/experiments.csv`), resumable | ✅ |
| `scripts/check_hla.py` | Check: the first feasible HLA equals `choose_subtask`'s choice at every step of a game | ✅ 0 mismatches |
| `scripts/baseline_snapshot.py` | Saves / compares the scores, nodes and actions of `search+search` (5 algorithms, 2 layouts), to prove a refactor changes nothing | ✅ |
| `results/` | Outputs: CSV, GIFs (git-ignored) | 📁 |
| `.env.example` | Template for each person's OpenAI key and model | ✅ |

## Setup (level 0)

Overcooked-AI requires **Python 3.10** (`requires-python = ">=3.10,<3.11"` in its
`pyproject.toml`). The repository is at version 2.0.0, but PyPI still serves 1.1.0, which fails
to import. We therefore install from a pinned commit of the
[official repository](https://github.com/HumanCompatibleAI/overcooked_ai), using `uv` as the
official README recommends.

**Received the project as a zip?** Unzip it, open a terminal inside the
`overcooked-search-llm` folder, and follow the steps below **skipping `git clone` and `cd`**
(start from `uv python install 3.10`, or from `conda create` in Option B).

### Option A: uv (recommended)

Project repository: **https://github.com/rparraguezs/overcooked-search-llm** (private; ask
Roberto for a collaborator invite).

Install uv first if `uv --version` fails: see
[uv installation](https://docs.astral.sh/uv/getting-started/installation/).
Run `git clone` from the folder that should *contain* the project; it creates
`overcooked-search-llm/` for you.

**macOS / Linux**

```bash
git clone https://github.com/rparraguezs/overcooked-search-llm.git
cd overcooked-search-llm
uv python install 3.10
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

**Windows (PowerShell, also the default VS Code terminal)**

```powershell
# Once per machine: install uv (then open a new terminal)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Once per machine: Overcooked-AI has file names longer than Windows' 260-char limit
git config --global core.longpaths true

git clone https://github.com/rparraguezs/overcooked-search-llm.git
cd overcooked-search-llm
uv python install 3.10
uv venv --python 3.10 .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
```

You do **not** need to download Python yourself: `uv python install 3.10` fetches it. (If you
install it manually anyway, note that 3.10.11 is the last 3.10 release with Windows/macOS
installers on python.org.)

### Option B: conda

```bash
conda create -n overcooked python=3.10 -y
conda activate overcooked
pip install -r requirements.txt    # Windows: run `git config --global core.longpaths true` first
```

### VS Code

1. Open the project folder: `code .` from the project root, or **File → Open Folder**.
2. **Ctrl+Shift+P → Python: Select Interpreter →** `.venv\Scripts\python.exe` (Windows) or
   `.venv/bin/python` (macOS/Linux).
3. New terminals (**Ctrl+`**) then activate `.venv` automatically. To activate by hand, use
   the command for the terminal's shell:

| Terminal shell | Activate command |
|---|---|
| PowerShell (Windows default) | `.venv\Scripts\activate` |
| Command Prompt (cmd) | `.venv\Scripts\activate.bat` |
| Git Bash | `source .venv/Scripts/activate` |
| macOS / Linux | `source .venv/bin/activate` |

You know it worked when the prompt starts with `(.venv)`.

### Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `uv` is not recognized | uv not installed, or terminal opened before installing | Install uv (command above), then open a **new** terminal |
| `source` is not recognized | `source` is the macOS/Linux command | Windows PowerShell: `.venv\Scripts\activate` |
| "running scripts is disabled on this system" | Windows PowerShell execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. Company laptop that refuses it: `Set-ExecutionPolicy -Scope Process Bypass` (current terminal only), or use a cmd terminal with `.venv\Scripts\activate.bat` |
| `Filename too long` / `Could not reset index file` during install | Overcooked-AI's demo assets exceed Windows' 260-character path limit | `git config --global core.longpaths true`, then retry. If it persists: `$env:UV_CACHE_DIR = "C:\uvc"` and retry |
| `code` is not recognized | VS Code's command-line launcher is not on PATH | In VS Code: **Ctrl+Shift+P → Shell Command: Install 'code' command in PATH**, or use File → Open Folder |
| `ModuleNotFoundError: No module named 'scipy'` | Overcooked-AI was installed from PyPI (`pip install overcooked-ai`, old 1.1.0) | Uninstall it and use `uv pip install -r requirements.txt` instead |
| `requires a different Python` | Environment is not Python 3.10 | Recreate it: `uv venv --python 3.10 .venv` |
| `git clone` says `Repository not found` or asks for a login | The repo is private and you are not a collaborator yet, or Git is not signed in to GitHub | Ask Roberto for the collaborator invite, accept it on GitHub, then clone again (sign in when prompted) |
| `uv python install` warns `... is not on your PATH` | uv's own Python folder is not on PATH | Safe to ignore: the project uses the Python inside `.venv` |

To get the latest README and code later: `git pull` from the project folder.

### API key

```bash
cp .env.example .env               # Windows PowerShell: copy .env.example .env
```

Then put your own `OPENAI_API_KEY` in `.env`.

`.env` is in `.gitignore`. Each of us uses our own key; never commit it.

### Check that everything works

```bash
python scripts/smoke_test.py       # Windows: python scripts\smoke_test.py
```

Expected output, and what it means:

- **Both kitchen maps.** `X` counter, `O` onion pile, `P` pot, `D` dish stack, `S` serving
  window; `↑0` / `↑1` are the two chefs and the direction they face.
- **`Random-agent team score: 0`.** Expected: random moves almost never complete a soup.
- **`Simulated step OK ... (original state untouched)`.** The simulator can predict a next
  state without changing the current one, which is what our search agents rely on.
- **`Computing MotionPlanner to be saved in ...`.** A one-time cache built per layout; normal.
- Last line: **`Smoke test passed.`**

Verified on Linux and on Windows (PowerShell, VS Code).

### Watch an episode (graphics)

Overcooked-AI's own renderer (`StateVisualizer`) draws each game state; this script plays one
episode and saves it as an animated GIF in `results/`:

```bash
python scripts/watch_episode.py                                  # Forced Coordination, 200 steps
python scripts/watch_episode.py --layout cramped_room --horizon 100
python scripts/watch_episode.py --fps 4 --out results/slow.gif   # slower playback
```

Open the GIF in any browser or image viewer (in VS Code, click it in the Explorer). The top
bar shows the current orders, the team score and the time step.

Both players are currently `RandomAgent`s, so expect a score of 0 and chefs wandering
around. To watch our own agents, edit `build_team()` in `scripts/watch_episode.py`. GIFs land
in `results/`, which git ignores.

### Play a game: `scripts/play_agents.py`

Plays **one full game between two agents** with our `SearchAgent`, prints every time step
and can save a GIF. It is the project's entry point for playing; it also plays the LLM teams
(`search+llm`, `llm+llm`) and the hybrid teams (`search+hybrid-test`, `search+hybrid`,
`hybrid+hybrid`).

```bash
python scripts/play_agents.py                                          # Cramped Room, A* + A*, 200 steps
python scripts/play_agents.py --layout forced_coordination --algo1 bfs  # mixed team
python scripts/play_agents.py --partner continue --horizon 300 --gif results/game.gif
python scripts/play_agents.py --partner recognize                       # 6 soups
python scripts/play_agents.py --partner recognize --convention          # v2: 120
python scripts/play_agents.py --team search+hybrid-test --partner recognize --convention  # v3 without GPT
```

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--layout` | `cramped_room`, `forced_coordination` | `cramped_room` | Kitchen to play in |
| `--team` | 6 teams, see below | `search+search` | Who plays (chef 0 + chef 1). Teams that call GPT need `.env` (see API key) |
| | `search+search` | | Two search agents (v1 / v2) |
| | `search+llm` | | Chef 0 = search agent, chef 1 = move-level LLM (GPT picks a move every step) |
| | `llm+llm` | | Two move-level LLM chefs |
| | `search+hybrid-test` | | Chef 0 = search agent, chef 1 = hybrid agent with the fake chooser `FirstFeasibleChooser` (no GPT, free; should play like `search+search`) |
| | `search+hybrid` | | Chef 0 = search agent, chef 1 = hybrid agent: GPT chooses the HLA, A* refines it (v3) |
| | `hybrid+hybrid` | | Two hybrid agents, each with its own GPT chooser (v3) |
| `--algo0`, `--algo1` | `bfs`, `dls`, `ids`, `astar`, `greedy` | `astar` | Search algorithm of chef 0 / chef 1 (ignored for an LLM chef) |
| `--partner` | `stay`, `continue`, `recognize` | `stay` | How each search agent predicts the other chef inside its search. `recognize` = plan recognition (see [Conflict Resolution Design](#conflict-resolution-design)) |
| `--convention` | flag | off | Apply the convention "lowest index wins ties" inside each search |
| `--llm-model` | model name | `OPENAI_MODEL` in `.env` | LLM model, for LLM and hybrid teams only |
| `--horizon` | number | `200` | Time steps to play |
| `--gif` | file path | none (no GIF) | Save the game as an animated GIF |

For a full explanation of each option (every value, default, example and the AIMA concept
behind it), run the helper:

```bash
python scripts/explain_options.py              # all options
python scripts/explain_options.py partner      # one option
python scripts/explain_options.py --list       # option names only
```

How it works (`main()` runs these in order):

| Function | What it does |
|---|---|
| `parse_args` | Reads the options above |
| `build_team` | `search+search`: two `SearchAgent`s, each with its own algorithm and its **own** partner-model object (`PARTNER_MODELS[name]()`), so their memories never mix. Hybrid teams: `LLMJobAgent`s, each with its own chooser object. Returns an `AgentPair` (first agent = chef 0) |
| `play` | Builds the kitchen (`OvercookedGridworld.from_layout_name`) and the game (`OvercookedEnv.from_mdp(horizon)`), then `env.get_rollouts(team, num_games=1)`. **Overcooked runs the loop**: it gives each agent its index and the kitchen, calls `reset()`, then calls both agents' `action(state)` every step |
| `print_summary` | One line per step from the trajectories: each chef's type, action (`Action.to_char`: ↑ ↓ → ← stay interact) and nodes expanded (from `step_info`), plus the running score |
| `save_gif` | Draws every state with Overcooked's `StateVisualizer` (headless pygame) and saves the GIF |

Example output:

```
Step   0 | Chef 0 (search) action: ↑, 8 nodes | Chef 1 (search) action: →, 4 nodes | Score so far: 0
...
Step  36 | Chef 0 (search) action: ↑, 5 nodes | Chef 1 (search) action: interact, 2 nodes | Score so far: 20
...
Final team score: 20
GIF saved: results/game.gif
```

**Current behavior (2026-11-14)**, Cramped Room, A* + A*, 200 steps:

| Command | Score | What happens |
|---|---|---|
| `--partner stay` | 20 | One soup at step 36, then **deadlock** from step 40: both chefs try to enter the single tile in front of the pot every step, collide and repeat |
| `--partner continue` | 0 | Stuck from about step 7 to the end (193 steps): repeating the last move says nothing about the partner's goal |
| `--partner recognize` | **120** | 6 soups, no stuck period, 12,008 nodes in total |
| `--partner recognize --convention` | **120** | 6 soups, no stuck period, 11,828 nodes in total |

Forced Coordination, A* + A*, 200 steps: **100 points** (5 soups, at steps 46, 91, 136, 153,
190) with **every** partner model, after the dish-rule fix. The chefs are separated by a
counter and can never block each other, so the partner model makes no difference there.

**All five algorithms** (Cramped Room, `recognize`, 200 steps, same algorithm for both chefs):

| Algorithm | Score | What happens |
|---|---|---|
| bfs | 120 | 6 soups |
| astar | 120 | 6 soups |
| dls | 0 | Deadlock from step 1: both chefs wait |
| ids | 0 | Livelock from step 32: `deliver` and `get_onion` keep trying to swap tiles; `--convention` does not fix it |
| greedy | 0 | Same livelock from step 31 |	 

Details, causes and AIMA references: [Conflict Resolution Design](#conflict-resolution-design).

### Optional: official verification

The official README verifies an installation by running the library's unit tests from a
source checkout. Those tests need fixture files that only exist in the clone:

```bash
git clone https://github.com/HumanCompatibleAI/overcooked_ai.git
cd overcooked_ai
uv venv --python 3.10 && uv sync
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python testing/overcooked_test.py      # expected: Ran 53 tests ... OK
```

For a guided tour of the API, see the official
[Overcooked Tutorial notebook](https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/Overcooked%20Tutorial.ipynb).

## Running the experiments

`scripts/run_experiments.py` plays every game of the study (v1, v2, v3 × both layouts, A* for
both chefs) through `build_team()` and `play()` of `play_agents.py`, and appends one row per
game to `results/experiments.csv`. The grid is the `VERSIONS` list at the top of the file.

```bash
python scripts/run_experiments.py --dry-run          # list the games and bound the GPT calls; plays nothing
python scripts/run_experiments.py --no-gpt           # only teams that never call GPT (free)
python scripts/run_experiments.py                    # everything (GPT teams cost money)
python scripts/run_experiments.py --versions v3 --layouts forced_coordination --repeats 5
python scripts/run_experiments.py --no-gpt --gif     # also save every game as a GIF
```

| Option | Default | Meaning |
|---|---|---|
| `--versions` | `v1 v2 v3` | Versions to run |
| `--layouts` | both | Layouts to run |
| `--teams` | all | Only these teams |
| `--repeats` | `3` | Games per GPT team (GPT is not deterministic). `search+search` is deterministic and runs once |
| `--horizon` | `200` | Time steps per game |
| `--llm-model` | `OPENAI_MODEL` in `.env` | GPT model |
| `--dry-run` | off | List the games, play nothing |
| `--no-gpt` | off | Skip every team that calls GPT |
| `--force` | off | Play again games already in the CSV |
| `--gif` | off | Save each game as an animated GIF in `results/gifs/<version>_<team>_<layout>_r<repeat>.gif` (`+` in the team becomes `-`), drawn from the **same** game as its CSV row |

- **Same game, several labels:** `llm+llm` ignores the search options, so it is the same game
  in v1 and v2; `search+search` has the same options in v2 and v3. Each is played once and
  written once per version (column `note` says `same game as ...`).
- **Resume:** rows are written as soon as each game ends. Running the same command again skips
  the games already in the CSV, so an interrupted batch continues where it stopped.
- **CSV columns:** `version, team, layout, horizon, repeat, partner, convention, score, soups`,
  then per chef (`chef0_...`, `chef1_...`): `kind` (search / llm / hybrid), `gpt_calls`,
  `tokens`, `invalid` (answers not in the allowed list), `nodes` (search nodes expanded); then
  `seconds, note, timestamp, gif`. GPT columns are empty for a search chef, `nodes` for an LLM
  chef. `gif` is the GIF's relative path, empty without `--gif`. Rows of the same game (e.g.
  `search+search` v2 and v3) point to the same GIF file. A CSV written before the `gif` column
  existed gets the new header automatically, with every old row kept.
- GIFs of earlier runs, made with `play_agents.py --gif`, are in `results/old_gifs/`.
- A summary per version is printed at the end: mean score [min-max], GPT calls, tokens.
- The API key is never printed (it is masked in error messages).

**Testing the GPT chooser without cost: `FAKE_GPT=1`.** With this environment variable,
`LLMJobChooser` uses `FakeGPT`, which answers with the most useful feasible job (deliver,
get soup, start cooking, ...) and 0 tokens, so no API call is made and nothing is charged.
`FAKE_GPT_NOISE=0.2` makes it pick a random feasible job 20% of the time. A `.env` is still
needed, because the chooser reads `OPENAI_MODEL` and builds the OpenAI client before replacing
it, but the placeholder key from `.env.example` is enough.

```bash
FAKE_GPT=1 python scripts/play_agents.py --team search+hybrid --partner recognize --convention
# Windows PowerShell:
$env:FAKE_GPT=1; python scripts/play_agents.py --team search+hybrid --partner recognize --convention
Remove-Item Env:FAKE_GPT       # back to the real GPT
```

Do not run `run_experiments.py` with `FAKE_GPT=1` on the real CSV: the CSV does not record it,
so the fake rows would look like GPT results (use `--teams` and a copy of the CSV, or delete
those rows afterwards).

## Results

Only measured numbers. 200 steps, A* for both chefs, one run each, unless noted.
The v1/v2/v3 grid comes from one run of
`python scripts/run_experiments.py --repeats 1 --gif` (5 Dec 2026, `gpt-4o`), so every
score below has a GIF of the same game in `results/gifs/` (the `gif` column of
`results/experiments.csv`).

**Score (points; one soup = 20)**, Cramped Room / Forced Coordination:

| Team | v1 (independent) | v2 (+ coordination rules) | v3 (+ hybrid LLM) |
|---|---|---|---|
| Search+Search | 20 / 100 | **120 / 100** | 120 / 100 (same game as v2) |
| Search+LLM | 0 / 0 (move-level) | 20 / 0 (move-level) | **120 / 100** (hybrid) |
| LLM+LLM | 0 / 0 (move-level) | 0 / 0 (same game as v1) | **120 / 100** (hybrid) |

v2 cut the Cramped Room search effort from **51,725 to 11,828 nodes** (both chefs together)
and from **15.8 s to 4.3 s**.

**GPT cost of v3** (both chefs together), Cramped Room / Forced Coordination:

| Team | GPT calls | Tokens | Invalid answers |
|---|---|---|---|
| Search + Hybrid | 27 / 91 | 5,934 / 20,911 | 0 / 0 |
| Hybrid + Hybrid | 66 / 200 | 14,592 / 46,034 | 1 / 0 |

GPT is not deterministic: an earlier v3 run of Hybrid + Hybrid (same code, no GIFs) scored
100 / 80 with 63 / 124 calls. The search teams and the cached move-level LLM gave identical
results in both runs.

**Hybrid agent (v3), 100 steps, `--partner recognize --convention`**, Cramped Room / Forced
Coordination:

| Chooser | Score |
|---|---|
| GPT, no kitchen map, original prompt | 0 / 40 |
| GPT, kitchen map, original prompt | **40 / 40** |
| Fake chooser (search rules, `FirstFeasibleChooser`) | 40 / 40 |

**Key findings**

- **The hybrid agent turns the LLM into a working teammate.** In v3 both LLM teams reach the
  search team's score (120 / 100); in v1 and v2 two LLM chefs scored 0. The hybrid matches the
  search rules but does not beat them: A* plans the moves either way, and GPT's job choices
  are about as good as the hand-written rules.

- **The move-level LLM freezes.** It behaves as a simple reflex agent (AIMA §2.4.2) caught in a
  loop: the same situation gives the same prompt, the prompt gets the cached answer, the
  answer does not change the state, so the next prompt is the same again.
- **Giving GPT the kitchen map was the decisive fix** for the hybrid agent: Cramped Room went
  from 0 to 40, matching the fake chooser that follows the search rules.

## Branches

| Branch | What it holds |
|---|---|
| `main` | Final version (v1, v2, v3) |
| `experiment/llm-jobs` | First hybrid agent, built with Claude Code; source of the earlier 400-step GPT results |
| `experiment/llm-memory` | Move-level LLM prompt variants with memory |
| `prompt-v2` | Prompt ablation; not used in the final version |

## Repository structure

```
scripts/smoke_test.py         environment check (run this first)
scripts/watch_episode.py      play one episode and save it as a GIF
scripts/play_agents.py        play one game between two agents (step log + optional GIF)
scripts/explain_options.py    explains every option of play_agents.py
scripts/run_experiments.py    runs the v1/v2/v3 experiment grid into results/experiments.csv
scripts/check_hla.py          check: first feasible HLA == choose_subtask (python -m scripts.check_hla)
scripts/baseline_snapshot.py  save / compare search+search behavior (python -m scripts.baseline_snapshot)
src/agents/search.py          search algorithms, partner models, jobs (choose_subtask)
src/agents/search_agent.py    SearchAgent: Overcooked Agent built on the search code
src/agents/partner_models.py  PlanRecognitionPartner (plan recognition, AIMA 18.1.4)
src/agents/hla.py             feasible_subtasks: the HLAs whose preconditions hold (AIMA 11.4)
src/llm/llm_partner.py        move-level LLM partner: state as text -> GPT -> one move
src/llm/llm_job_agent.py      LLMJobAgent: hybrid agent (chooser picks the HLA, A* refines it)
src/llm/job_chooser.py        LLMJobChooser: GPT chooses the HLA; FakeGPT for FAKE_GPT=1
results/                      experiment outputs: CSV, GIFs (ignored by git)
```

The experiment runner lives in `scripts/`, so there is no separate `experiments/` folder.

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

### The plug-in point: the `Agent` interface

Overcooked-AI defines a base class `Agent` (`overcooked_ai_py.agents.agent`). Every player,
whether ours or built in (like `RandomAgent`), implements one method:

```
action(state)  ->  (action, info_dict)
```

It receives the current `OvercookedState` and returns one of the six actions plus an optional
dictionary that is saved in the trajectory for later analysis. Both our search agents and the
LLM partner are classes that inherit from `Agent` and implement `action(state)`.

### What happens each time step

```
OvercookedEnv (the game)
   │  current state
   ├──────────────────────────────┐
   ▼                              ▼
Search agent: action(state)     LLM partner: action(state)
   │  builds a search tree:        │  state → text prompt → GPT → action
   │  expand node =                │
   │   mdp.get_state_transition(   │
   │     state, joint_action)      │
   │  evaluate with heuristic      │
   │  return best first move       │
   ▼                              ▼
         joint action (a0, a1)
                  │
                  ▼
   OvercookedEnv applies it → new state → repeat until the horizon
```

- **Real play** happens only in `OvercookedEnv`; it calls each agent's `action(state)` and
  applies the joint action.
- **Imagined play** happens inside the search agent: `mdp.get_state_transition(state,
  joint_action)` returns the next state *without changing* the real one (the property checked
  by `scripts/smoke_test.py`). The search agent can explore as many future states as its
  budget allows.
- The simulator needs a **joint** action (one move per player). Inside the search tree, the
  partner's move must therefore be **predicted** by a partner model; this is a design decision
  of the project.
- `AgentPair(agent_0, agent_1)` assembles a team. In `scripts/smoke_test.py` both slots hold
  `RandomAgent`; experiments will place a search agent and/or the LLM partner there.

## Game Rules

The rules as Overcooked-AI 2.0.0 implements them for our two layouts (default settings).
Checked in the library source (`overcooked_mdp.py`) and by simulating one full soup.

**Goal:** deliver onion soups. Each correct soup adds **+20** to the shared team score.

### Making one soup

1. Pick up an onion from an onion pile (`O`) with INTERACT.
2. Put it in a pot (`P`) with INTERACT. A pot holds up to 3 ingredients.
3. With **3 onions** in the pot, **start cooking** with INTERACT while holding nothing. The
   pot does **not** start by itself.
4. Cooking takes **20 steps**. The chefs can do other things meanwhile.
5. Take a dish from the dish pile (`D`), then INTERACT on the pot to collect the soup.
6. Deliver it at the serving window (`S`) with INTERACT: **+20**.

One chef working alone in Cramped Room delivers the first soup at step 43.

### Movement and interaction

- Six actions: north, south, east, west, stay, interact.
- INTERACT acts on the tile the chef is **facing**. Moving into a counter or wall does not
  move the chef, it only turns it; this is how a chef faces a pot or dispenser.
- A chef carries **at most one item**. INTERACT on an empty counter (`X`) puts the item down,
  and INTERACT on a counter with an item picks it up. This is how handoffs work in Forced
  Coordination.
- **Collisions:** if both chefs try to enter the same tile, or to swap places, **both stay
  where they were**.
- Everything is **deterministic**: no randomness.

### Scoring

- **Sparse reward (the team score):** +20 per delivered soup that matches an order. In our
  layouts the only order is onion × 3. A soup with 1 or 2 onions can be cooked but earns 0.
- **Shaped rewards (not part of the score):** the library also reports small rewards for
  useful sub-steps: +3 for putting an ingredient in a pot, +3 for picking up a dish when it is
  useful, +5 for picking up a soup. `get_state_transition` returns both:
  `info["sparse_reward_by_agent"]` and `info["shaped_reward_by_agent"]`.
- The game ends after a fixed number of steps, the **horizon**, which we set
  (`OvercookedEnv.from_mdp(mdp, horizon=...)`; our scripts use 200 to 400).

## Design Decisions

Decisions agreed for the project, with the reason for each.

### Game type: cooperative, with a single shared utility

- Overcooked-AI is a **cooperative (common-payoff) game**: both chefs receive the same reward,
  +20 per delivered soup, so whatever helps one helps the other.
- Both players maximize **one shared utility: the team score**. No player has a utility of its
  own.
- Why: this follows the professor's guidance to stay with the standard single-utility setting
  instead of a general-sum game where players have different utilities. With one shared
  utility, the team can be treated as a single decision-maker and the standard search
  methods from the course apply directly.
- Terminology: in the report and slides we call it a *cooperative (common-payoff) game* with a
  *single shared utility*.

### Consequences for the objectives

- **Dropped:** the K-weighted individual utility terms from sub-objective 1. Giving each
  player its own term would create different utilities per player, the setting we decided to
  avoid.
- **Kept as a measurement only:** each player's contribution (subtask share: the steps each
  player completed in delivered soups). It is reported after the game and never changes what
  either player is trying to maximize.
- **The search agent** optimizes the shared team score over joint actions
  `(own action, partner action)`.

### Environment classification (AIMA ch. 2)

Overcooked-AI as our project runs it, from the search agent's point of view:

| Property | Overcooked (our project) | Why |
|---|---|---|
| Observability | **Fully observable** | The agent sees the whole state: both chefs, held items, pots, counters |
| Agents | **Multiagent, cooperative** | Two chefs maximizing one shared utility |
| Determinism | **Deterministic** | The same state and joint action always give the same next state (no randomness). AIMA ignores uncertainty that comes only from other agents' choices, as in chess |
| Episodic / sequential | **Sequential** | Each action changes the state that later decisions depend on |
| Static / dynamic | **Static** | The game waits until both players have chosen; deliberation time does not change the state |
| Discrete / continuous | **Discrete** | Grid cells, 6 actions, whole time steps |
| Known / unknown | **Known** | The agent has the rules (transition model) through `mdp.get_state_transition` |

Notes:

- Not knowing the partner's **next move** is not partial observability: the state is fully
  visible. It comes from the environment being **multiagent**. Only the partner's
  intentions (its plan or sub-goal) are hidden.
- Both chefs move **simultaneously** (a joint action `(a0, a1)` per step), unlike chess where
  players alternate. The search tree therefore cannot simply alternate "my move, partner's
  move" as minimax does.
- Treating the partner's move as random (for example with expectimax) would be a choice of
  **partner model**, not a property of the environment.
- Most properties fall on the "easy" side, which is why classic search (BFS, A*) fits the
  project. The one hard part is predicting the partner.
- Contrast with real-time games such as Cadillacs and Dinosaurs (about 60 frames per
  second): those are **dynamic**, since the world keeps moving while a slow LLM deliberates.
  This is why the project uses Overcooked-AI.

### Decided along the way

- How the search agent predicts the partner's move inside its search tree (the partner
  model): plan recognition, see [Conflict Resolution Design](#conflict-resolution-design).
- States that differ only in `timestep` are the same search node (see
  [State Representation](#state-representation)): `StateKey`, i.e. a **graph search** that
  checks for **redundant paths**, AIMA 4th ed. §3.3.3.

## Conflict Resolution Design

How two search agents avoid getting in each other's way. Terms and section numbers follow
**AIMA 4th edition** (Russell & Norvig), Chapter 18 "Multiagent Decision Making" unless noted.
Status: implemented (results below are from 2026-11-14). Both failures are solved: the Cramped Room deadlock and the Forced Coordination dish rule.

### The problem in AIMA's terms

| Our situation | AIMA term | Where |
|---|---|---|
| The other chef is also a decision maker with its own plan | **Counterparts** | §18.1.2, p. 600 |
| Both chefs maximize the same team score | **Common goal** | §18.1.2, p. 600 |
| They must not block or collide with each other | **Coordination problem**: decision makers with a common goal must make sure they are "not accidentally fouling up each other's plans" | §18.1.2, p. 600 |
| Each chef plans on its own, but they act in the same kitchen | **Multiagent planning** with decentralized execution (each agent executes its own part) | §18.1.1, §18.1.4 |
| One step = both chefs' moves at once | **Joint action** ⟨a₁, a₂⟩; a plan of joint actions is a **joint plan** | §18.1.3, p. 603 |
| 6 moves per chef → 36 combinations per step | **Joint planning problem** with branching factor **bⁿ** (b = 6, n = 2) | §18.1.3, p. 603 |

### Symptoms observed (search agent + search agent, partner model `stay`)

1. **Failed searches.** Each chef predicts that the other one stays still. When the partner
   stands on the only tile in front of the pot, the search imagines it there forever, so the
   goal is unreachable: the search uses its whole 5,000-node budget and returns STAY. It
   resolves when the partner leaves, but these are the most expensive steps of the game.
2. **Deadlock.** Both chefs want the tile in front of the pot. Each predicts the other stays,
   so both step in at the same time, collide (Overcooked: both stay put) and repeat forever.

AIMA's doubles-tennis example (§18.1.4, p. 604) describes the root cause: when each agent
computes "the joint solution" and executes its own part, "the 'the' in 'the joint solution' is
misleading". Several joint plans reach the goal, and if the agents pick different ones, both
fail.

### Design: plan recognition + joint actions + a convention

AIMA §18.1.4 (pp. 604–605) gives three ways for agents with a common goal to agree on a joint
plan: a **convention**, **communication**, or **plan recognition**. Overcooked has no
communication channel, so we combine the other two:

| Piece | AIMA definition | Our implementation |
|---|---|---|
| **Plan recognition** | Coordination in which one agent infers the joint plan from the other's actions; it "works when a single action (or short sequence of actions) by one agent is enough for the other to determine a joint plan unambiguously" (§18.1.4, p. 605) | `PlanRecognitionPartner` in `src/agents/partner_models.py` |
| **Joint actions** | The single action *a* is replaced by ⟨a₁, …, aₙ⟩ (§18.1.3) | Each search step simulates ⟨our move, partner's predicted move⟩ with `get_state_transition` |
| **Convention** | "Any constraint on the selection of joint plans" (§18.1.4, p. 605) | **Lowest index wins ties**, applied inside each search (`SearchAgent(use_convention=True)`) |

**Plan recognition, step by step** (`PlanRecognitionPartner`, same interface as the partner
models in `search.py`: `reset`, `observe`, `predict`, plus `possible_moves`):

1. **Candidate targets from observable facts** (option A): the partner's held item **and the
   pot status**, so goals that are impossible right now are not candidates:

   | Partner holds | Candidate targets |
   |---|---|
   | nothing | a pot only if it is **full and not cooking** (to start it); the dish pile only if a soup is cooking or ready; the onion piles only if a pot needs onions |
   | onion | pots that need onions |
   | dish | pots with a soup cooking or ready |
   | soup | serving window |

2. **Recognized target:** in each real step, `observe` compares the partner's Manhattan
   distance (the heuristic of AIMA §3.6) to every candidate in the previous and the current
   step. The target it got closer to is the one it is heading to. If it did not move, the
   previous belief is kept while it still fits; otherwise, the nearest candidate.
3. **Prediction:** `predict` returns one step toward the recognized target; when adjacent,
   it turns to face the target, then INTERACT. In the imagined future, if the partner's held
   item changes, the nearest new candidate is used.
4. **Ambiguity** (option B): AIMA states that plan recognition "works when a single action
   (or short sequence of actions) by one agent is enough for the other to determine a joint
   plan **unambiguously**" (§18.1.4, p. 605). When that condition fails, because the partner
   did not move (no information) or several candidates are equally close (a tie), the
   recognition is marked **ambiguous** and `possible_moves` returns the first step toward
   **every** plausible target. This is a **set of possible outcomes**, the same idea as AIMA's
   RESULTS function for nondeterministic actions, which "returns a set of possible outcome
   states" (§4.3, p. 123). We only use it for the first step; we do not build a full
   conditional plan (AND–OR search, §4.3).

This uses only what is **observable** (positions, held items, pot status), so it also works
when the partner is the LLM agent, whose decision procedure we do not know.

**The convention: lowest index wins ties.** A *conflict* is a joint action in which both
chefs would end on the same tile, or swap tiles. Inside each chef's search:

| Chef | Rule applied in its `successors` |
|---|---|
| Chef 0 (lowest index) | If its move conflicts with the partner's predicted move, it assumes the partner **yields** (STAY) |
| Chef 1 | Moves that conflict with the partner's predicted move are **not generated** (not allowed). At the first step, if the recognition is **ambiguous**, moves that conflict with **any** of the partner's `possible_moves` are not generated either (option B) |

A conflict requires **both** chefs to move (into the same empty tile, or swapping). A chef
that stays on its tile keeps it: if the other walks into it, Overcooked just blocks the
walker, which is not a tie.

Applying the same rule in both searches is what makes it a convention: both chefs imagine the
same outcome of a conflict, so they select compatible joint plans, as with AIMA's "stay on the
right-hand side of the road".

**Why not the alternatives** (decision of 2026-11-14): search over all 36 joint actions
without a partner model would make the branching factor bⁿ and still leave the agents free to
pick different joint plans; recomputing the partner's plan with its own search algorithm only
works when the partner is a search agent, not the LLM.

### How to run it

```bash
python scripts/play_agents.py --partner recognize                 # plan recognition only
python scripts/play_agents.py --partner recognize --convention    # plan recognition + convention
python scripts/play_agents.py --partner stay                      # baseline (previous behavior)
```

### Results so far (A* + A*, 200 steps)

Changes on top of the initial design, in the order they were made (all 2026-11-14):

1. **Stricter goal check (IS-GOAL) for `put_onion_in_pot`** (`SearchAgent._own_goal`; part of
   the final v2 design, `search.py` is unchanged). The original goal check, the job's **IS-GOAL** method that defines its **goal states** (AIMA §3.1),
   "hands empty and the pot total increased", checks a **team** outcome: in a chef's
   imagination the *partner's* onion could satisfy it while the chef just dropped its own
   onion on a counter. This free-riding caused a "politeness" livelock. The new test also
   requires that no new onion appeared on a counter, so only **our own** onion counts.
2. **Conflict definition corrected:** the convention applies only when **both** chefs move.
3. **Option A:** candidate targets use pot status.
4. **Option B:** chef 1 yields to any plausible move of chef 0 when recognition is ambiguous.
5. **Dish rule** (`SearchAgent._dish_rule`; part of the final v2 design, `search.py` is
   unchanged). `choose_subtask` only sent an empty-handed chef to get a dish if no dish was
   "taken", and counted a dish **lying on a counter** as taken, so in Forced Coordination the
   chef at the pots never collected the dish its partner handed over. Corrected rule, based
   on giving each chef only jobs it can complete from its own area (cf. **applicable**
   actions: `ACTIONS(s)` returns the actions that "can be executed in s", AIMA §3.1):

   > An empty-handed chef gets `get_dish` (from a dish pile **or a counter** it can reach) if
   > it can reach **a pot with a soup cooking or ready**, and **no chef already holds** a dish
   > or a soup. Starting a full pot still comes first.

   A chef that cannot reach any pot never takes a dish from a counter, so a dish handed over
   is not picked back up (no ping-pong).

Cramped Room:

| Partner model | Convention | After change | Score | Soups at step | Total nodes | 5,000-node failures | Longest stuck streak |
|---|---|---|---|---|---|---|---|
| stay (baseline) | no | — | 20 | 36 | 51,725 | 8 | deadlock from step 40 |
| stay | yes | 2 | 20 | 36 | 51,725 | 8 | deadlock |
| continue | no | 4 (A+B) | 0 | — | 12,571 | 2 | stuck from about step 7 (193 steps) |
| recognize | no | 1 | 100 | 36, 72, 105, 141, 174 | 181,787 | 36 | none |
| recognize | yes | 2 | 80 | 36, 72, 105, 141 | 127,450 | 25 | stuck from step 143 |
| **recognize** | no | **4 (A+B)** | **120** | 33, 67, 99, 131, 163, 195 | **12,008** | **2** | none |
| **recognize** | **yes** | **4 (A+B)** | **120** | 34, 68, 100, 132, 164, 196 | **11,828** | **2** | none |

Forced Coordination (after change 5):

| Partner model | Convention | Score | Soups at step | Total nodes | 5,000-node failures |
|---|---|---|---|---|---|
| stay | no | **100** | 46, 91, 136, 153, 190 | 1,974 | 0 |
| continue | no | **100** | 46, 91, 136, 153, 190 | 1,994 | 0 |
| recognize | no | **100** | 46, 91, 136, 153, 190 | 2,238 | 0 |
| recognize | yes | **100** | 46, 91, 136, 153, 190 | 2,238 | 0 |

Before change 5, Forced Coordination scored **0** in every configuration. Change 5 does not
affect Cramped Room (same scores as above).

**Findings**

- **The deadlock is solved.** Plan recognition plus the stricter goal check removed it
  (change 1): the partner is no longer imagined frozen, and each chef only counts its own
  contribution.
- **Option A made the search about 15× cheaper** (181,787 → 12,008 nodes; failed searches
  36 → 2) and added a sixth soup. With impossible goals removed from the candidates, the
  predicted partner behaves realistically, so far fewer imagined futures block the goal.
- **Option B removed the convention's stuck state** (step 143 onward, 80 → 120). That stuck
  state was the case AIMA warns about: a partner standing still gives no information, so
  recognition was ambiguous and the two chefs predicted different joint plans. Yielding to
  every plausible move keeps chef 1 consistent with the convention.
- **The convention now neither helps nor hurts in Cramped Room** (120 with and without).
  With good recognition, conflicts are rare here; it may matter more in other layouts or with
  the LLM partner.
- **`continue` (repeat the partner's last move) scores 0**, worse than assuming the partner
  never moves (`stay`, 20). Momentum alone does not reveal the partner's **goal**: a chef that
  just turned or stopped looks frozen, so predictions are wrong exactly at the moments that
  matter. This supports AIMA's condition that plan recognition needs actions that determine
  the plan unambiguously (§18.1.4). Together the three models form a progression:
  no prediction (`stay`), naive prediction (`continue`), goal-based prediction (`recognize`).
- **The dish rule fixed Forced Coordination** (0 → 100, 5 soups) for every partner model.
  Handoffs over the counter already worked; the missing piece was letting the chef at the
  pots collect a dish left on the counter.
- **In Forced Coordination the partner model makes no difference** (100 for all four): the
  counter separates the chefs, so they never compete for a tile, and every prediction leads
  to the same plans. Coordination there is about **task sequencing** (handoffs), while in
  Cramped Room it is about **sharing space**, where plan recognition is decisive.

### Still open

- Repeat the v3 GPT runs (`--repeats 3`) and report mean and range in [Results](#results).
- Report the five algorithms on Forced Coordination (the README only reports Cramped Room).
- Fix or report the DLS deadlock and the IDS/greedy swap livelock in Cramped Room
  (`--convention` does not resolve them).
- Move-level LLM partner: a repeated situation reuses GPT's earlier answer, so the chef freezes
  when that answer has no effect. Prompt variants with memory are on `experiment/llm-memory`
  (not in `main`).
- Measure whether the full 36 joint actions per step are ever needed.

## State Representation

Overcooked-AI splits the game into a **static map** and a **dynamic state**. Everything below
was checked against the library source and a live game.

### Static part: the map (in `mdp`, not in the state)

`mdp.terrain_mtx` holds the kitchen layout, which never changes during a game, so it is not
copied into every state. Cramped Room:

```
mdp.terrain_mtx = [['X','X','P','X','X'],      X counter   O onion pile   P pot
                   ['O',' ',' ',' ','O'],      D dish pile S serving window
                   ['X',' ',' ',' ','X'],      ' ' floor (walkable)
                   ['X','D','X','S','X']]
```

**Coordinates** are `(x, y)` = (column, row), with `(0, 0)` at the top-left and `y` growing
downward. So the pot above is at `(2, 0)`, and moving **north** is `(0, -1)`.

### Dynamic part: `OvercookedState`

| Field | Contents | Example |
|---|---|---|
| `players` | Tuple with one `PlayerState` per chef: `position`, `orientation`, `held_object` | `position=(1, 2)`, `orientation=(0, -1)` (facing north), `held_object=None` |
| `objects` | Dict `position → object` for everything lying in the world: items on counters and soups in pots | `{}` at the start |
| `timestep` | Number of steps played so far | `0` at the start |
| `all_orders` / `bonus_orders` | Requested recipes | `[{'ingredients': ('onion', 'onion', 'onion')}]` |

Objects are `ObjectState` (onion, dish, ...) or, in pots, `SoupState`. A soup exposes
`ingredients`, `is_cooking` and `is_ready`. Its `recipe` and `cook_time` raise an error until
the soup has started cooking, so check `is_cooking` first.

### Example: six steps in Cramped Room

Chef 0 moves north, turns west, picks up an onion, moves east, turns north and puts the onion
in the pot. The resulting state:

```
players[0].held_object  →  None             (the onion is now in the pot)
objects                 →  {(2, 0): SoupState(ingredients=['onion'], is_cooking=False)}
timestep                →  6

mdp.state_string(state):
X       X       P{ø     X       X           P{ø = pot containing one onion
O               ↑0      ↑1      O           ↑0 / ↑1 = chef 0 / chef 1, facing north
X                               X
X       D       X       S       X
```

### Equality and hashing (matters for search)

- States are **hashable**, so they can go in a Python `set` or `dict` (for example a visited
  set or a cost table).
- `state1 == state2` **includes `timestep`**: two states with the same positions, objects and
  orders but a different step number are *not* equal. The hash ignores the timestep, but
  equality does not.
- `state1.time_independent_equal(state2)` compares everything **except** the timestep.
- Whether the search treats "same situation, different timestep" as one node or two is a
  **project design decision**.

### Useful methods

| Method | Purpose |
|---|---|
| `mdp.get_state_transition(state, joint_action)` | Next state for a joint action (input state untouched) |
| `state.deepcopy()` | Independent copy of a state |
| `mdp.state_string(state)` | Text drawing of the state (as above) |
| `state.to_dict()` / `OvercookedState.from_dict(d)` | Convert to and from plain dictionaries (for logging or saving) |

## Developing with this setup

### Daily routine

```bash
git pull                              # get your teammate's latest work
.venv\Scripts\activate                # Windows (macOS/Linux: source .venv/bin/activate)
uv pip install -r requirements.txt    # only if requirements.txt changed in the pull
python scripts/smoke_test.py          # quick sanity check, optional
```

### Adding an agent

1. Create a file in `src/agents/` (search agents) or `src/llm/` (LLM partner), for example
   `src/agents/my_agent.py`.
2. Define a class that inherits from `overcooked_ai_py.agents.agent.Agent` and implements
   `action(self, state)`, returning `(action, info_dict)`.
3. Import it elsewhere as `from src.agents.my_agent import MyAgent`.

What Overcooked-AI gives every agent automatically (verified in the library source):

| Attribute / hook | Set by | Meaning |
|---|---|---|
| `self.agent_index` | `AgentPair` | `0` or `1`: which player you are. Your move goes in this position of a joint action |
| `self.mdp` | `OvercookedEnv`, before each episode | The layout and rules; use `self.mdp.get_state_transition(...)` to simulate |
| `reset()` | Called between episodes | Override it to clear per-episode memory (call `super().reset()` too) |

Rules of the interface:

- `action(state)` must return one of the six values in `Action.ALL_ACTIONS`.
- Never modify the `state` you receive; simulate on the states returned by
  `get_state_transition` instead.
- Use `info_dict` to record anything useful for analysis (for example nodes expanded or
  decision time). It is stored in the episode record under `ep_infos`.

### Trying an agent

Edit `build_team()` in `scripts/watch_episode.py`, put your agent in one of the two slots,
then run `python scripts/watch_episode.py` and open the GIF in `results/`. Keep
`scripts/smoke_test.py` passing.

Any new script in `scripts/` that imports from `src/` needs the same
three lines at the top that `watch_episode.py` has:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

### Working together on GitHub

- `git pull` before you start and `git push` when a piece works; keep commits small.
- If you change `requirements.txt`, tell your teammate so they rerun the install.
- `results/` and `.env` are git-ignored. Share a result you want to keep by saving a
  summary elsewhere (for example a release asset or the report), never by committing your
  `.env`.
- To avoid conflicts, agree on who edits which file; separate files per agent help.

## Overcooked-AI pieces we will use

| What | Where |
|---|---|
| Load a layout | `OvercookedGridworld.from_layout_name("forced_coordination")` |
| Start state | `mdp.get_standard_start_state()` |
| Simulate a joint action (deterministic; does not modify the input state) | `mdp.get_state_transition(state, (a0, a1))` |
| The 6 actions | `Action.ALL_ACTIONS`: N, S, E, W, STAY, INTERACT |
| Run a full episode | `OvercookedEnv.from_mdp(mdp, horizon=400)` + `AgentPair(...)` |
| Text view of a state | `mdp.state_string(state)` |
| Base class for our agents | `overcooked_ai_py.agents.agent.Agent` (implement `action(state)`) |
| Build a two-player team | `AgentPair(agent_0, agent_1)` |
| Draw a state as an image | `StateVisualizer().render_state(state, grid=mdp.terrain_mtx)` |

## References

- Carroll et al. (2019). *On the Utility of Learning about Humans for Human-AI Coordination.* NeurIPS 2019. Layouts: §4.1, Fig. 3. [arXiv:1910.05789](https://arxiv.org/abs/1910.05789)
- Russell, S. & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson. Ch. 2 (environments), Ch. 3 (search: §3.1 problem formulation, goal states and IS-GOAL, §3.3.3 redundant paths, §3.6 heuristics), Ch. 4 (§4.3 nondeterministic actions, RESULTS), Ch. 18 (multiagent decision making, §18.1).
- Agashe et al. (2023). *LLM-Coordination: Evaluating and Analyzing Multi-agent Coordination Abilities in Large Language Models.* [arXiv:2310.03903](https://arxiv.org/abs/2310.03903) · [code](https://github.com/eric-ai-lab/llm_coordination)
- Overcooked-AI: [github.com/HumanCompatibleAI/overcooked_ai](https://github.com/HumanCompatibleAI/overcooked_ai)
