# Cooperative Search Agent + LLM in Overcooked-AI

CIS 579 Artificial Intelligence, Fall 2026, University of Michigan-Dearborn
Team: Feride Skender, Roberto Parraguez

A search-based agent and a GPT-4-family LLM play Overcooked-AI as teammates. We compare
uninformed and informed search strategies as the LLM's partner on two layouts:
**Forced Coordination** (high coordination) and **Cramped Room** (low-coordination control).

## Setup (level 0)

Overcooked-AI requires **Python 3.10** (`requires-python = ">=3.10,<3.11"` in its
`pyproject.toml`). The repository is at version 2.0.0, but PyPI still serves 1.1.0, which fails
to import. We therefore install from a pinned commit of the
[official repository](https://github.com/HumanCompatibleAI/overcooked_ai), using `uv` as the
official README recommends.

### Option A: uv (recommended)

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

## Repository structure

```
scripts/smoke_test.py   environment check (run this first)
scripts/watch_episode.py  play one episode and save it as a GIF
src/agents/             search agents (BFS, depth-limited, A*, greedy best-first)
src/llm/                LLM partner: state-to-text, prompts, OpenAI calls
experiments/            scripts that run pairings and layouts
results/                experiment outputs (ignored by git)
```

## How our code interacts with Overcooked-AI

We **never modify Overcooked-AI**. It is installed as a library inside `.venv`
(`.venv/.../site-packages/overcooked_ai_py/`), and our code **imports** it, the same way an
application uses an SDK without changing the system behind it.

| Part | Location | Changed by |
|---|---|---|
| The game: rules, layouts, simulator | `overcooked_ai_py` (installed in `.venv`) | Nobody, read-only |
| Search agents | `src/agents/` | Us |
| LLM partner | `src/llm/` | Us |
| Experiment runs and results | `experiments/`, `results/` | Us |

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
- Agashe et al. (2023). *LLM-Coordination: Evaluating and Analyzing Multi-agent Coordination Abilities in Large Language Models.* [arXiv:2310.03903](https://arxiv.org/abs/2310.03903) · [code](https://github.com/eric-ai-lab/llm_coordination)
- Overcooked-AI: [github.com/HumanCompatibleAI/overcooked_ai](https://github.com/HumanCompatibleAI/overcooked_ai)
