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

Windows troubleshooting:

| Error | Fix |
|---|---|
| `uv` is not recognized | Install uv (command above), then open a **new** terminal |
| `source` is not recognized | That is the macOS/Linux command; use `.venv\Scripts\activate` |
| "running scripts is disabled on this system" | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once (company laptop: `Set-ExecutionPolicy -Scope Process Bypass` for the current terminal only) |
| `Filename too long` during install | Run `git config --global core.longpaths true`; if it persists, `$env:UV_CACHE_DIR = "C:\uvc"` and retry |

In VS Code, open the folder (`code .`), then **Ctrl+Shift+P → Python: Select Interpreter →
`.venv\Scripts\python.exe`**. New terminals will activate `.venv` automatically.

### Option B: conda

```bash
conda create -n overcooked python=3.10 -y
conda activate overcooked
pip install -r requirements.txt
```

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

You should see both kitchens printed, a random-agent score (usually 0), and
`Smoke test passed.`

### Optional: official verification

The official README verifies an installation by running the library's unit tests from a
source checkout. Those tests need fixture files that only exist in the clone:

```bash
git clone https://github.com/HumanCompatibleAI/overcooked_ai.git
cd overcooked_ai
uv venv --python 3.10 && uv sync
source .venv/bin/activate
python testing/overcooked_test.py      # expected: Ran 53 tests ... OK
```

For a guided tour of the API, see the official
[Overcooked Tutorial notebook](https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/Overcooked%20Tutorial.ipynb).

## Repository structure

```
scripts/smoke_test.py   environment check (run this first)
src/agents/             search agents (BFS, depth-limited, A*, greedy best-first)
src/llm/                LLM partner: state-to-text, prompts, OpenAI calls
experiments/            scripts that run pairings and layouts
results/                experiment outputs (ignored by git)
```

## Overcooked-AI pieces we will use

| What | Where |
|---|---|
| Load a layout | `OvercookedGridworld.from_layout_name("forced_coordination")` |
| Start state | `mdp.get_standard_start_state()` |
| Simulate a joint action (deterministic; does not modify the input state) | `mdp.get_state_transition(state, (a0, a1))` |
| The 6 actions | `Action.ALL_ACTIONS`: N, S, E, W, STAY, INTERACT |
| Run a full episode | `OvercookedEnv.from_mdp(mdp, horizon=400)` + `AgentPair(...)` |
| Text view of a state | `mdp.state_string(state)` |

## References

- Carroll et al. (2019). *On the Utility of Learning about Humans for Human-AI Coordination.* NeurIPS 2019. Layouts: §4.1, Fig. 3. [arXiv:1910.05789](https://arxiv.org/abs/1910.05789)
- Agashe et al. (2023). *LLM-Coordination: Evaluating and Analyzing Multi-agent Coordination Abilities in Large Language Models.* [arXiv:2310.03903](https://arxiv.org/abs/2310.03903) · [code](https://github.com/eric-ai-lab/llm_coordination)
- Overcooked-AI: [github.com/HumanCompatibleAI/overcooked_ai](https://github.com/HumanCompatibleAI/overcooked_ai)
