# AI-use declaration (DRAFT)

CIS 579 Artificial Intelligence, Fall 2026, University of Michigan-Dearborn
Project: Cooperative Search Agent + LLM in Overcooked-AI
Team: Feride Skender, Roberto Parraguez

> **Draft.** To be checked against the course AI-use policy and completed by both team
> members before submission.

This declaration covers the use of generative AI tools to build the project. GPT models used
**inside** the project as agents (the move-level LLM partner and the hybrid agent's HLA
chooser) are part of the system under study, not help with the work. They are described in
`README.md`.

## 1. Tools used

| Tool | Used by |
|---|---|
| Claude (chat assistant, Anthropic) | Roberto |
| Claude Code (coding assistant in the editor, Anthropic) | Roberto |
| *(Feride: tools to be added, see section 6)* | Feride |

## 2. What each tool was used for (Roberto)

**Claude (chat)**

- Explanations of AIMA 4th ed. concepts used in the project, for example agent types,
  hierarchical planning, execution monitoring, plan recognition and conventions.
- Code reviews of our own code.
- Analysis of game logs and experiment results.
- The `prompt-v2` branch (prompt ablation; not used in the final version).
- The project summary.

**Claude Code**

- The first hybrid agent, on branch `experiment/llm-jobs` (not the final version, see
  section 3).
- `scripts/run_experiments.py` (experiment runner) and the teams `search+hybrid` and
  `hybrid+hybrid` in `scripts/play_agents.py`.
- The v1.0 release clean-up: README update, option help, comments and docstrings, pinned
  versions, and this draft.

## 3. Parts that received substantial AI help

- `scripts/run_experiments.py`, written by Claude Code from our specification (grid, metrics,
  resume behavior).
- The hybrid teams in `scripts/play_agents.py` (`search+hybrid`, `hybrid+hybrid`).
- The first hybrid agent on `experiment/llm-jobs`, an exploratory version whose 400-step GPT
  results are earlier results of the project. It is not the code in `main`.
- The prompt-ablation branch `prompt-v2`.
- Documentation: `README.md` sections and this file.

## 4. What we did independently

- **Roberto wrote the final hybrid agent himself**, step by step: `src/agents/hla.py` (the
  HLAs and their preconditions) and `src/llm/llm_job_agent.py` (`LLMJobAgent`: chooser picks
  the HLA, A* refines it, execution monitoring, yield, fallback, wait rule).
- *(Roberto: add any other independent work here, e.g. the project design.)*
- *(Feride: own independent work to be added, see section 6.)*

## 5. How AI output was checked

- **Against the search baseline.** The hybrid agent was verified to reproduce the search agent
  exactly when its choices are the search rules:
  - `python -m scripts.check_hla`: the first feasible HLA equals `choose_subtask`'s choice at
    every step of a 400-step game on both layouts, **0 mismatches**.
  - `python -m scripts.baseline_snapshot compare`: scores, nodes and every action of
    `search+search` (5 algorithms × 2 layouts) are **identical** before and after the
    refactor of `SearchAgent`.
  - The hybrid with the fake chooser (`search+hybrid-test`) gets the same scores as
    `search+search`.
- **Known scores re-run as checks:** for example `search+search` v2 on Cramped Room at 200
  steps scores 120.
- **No real API calls in tests:** AI-written code that calls GPT was tested with fake OpenAI
  clients and fake choosers (`FAKE_GPT=1`).
- *(Roberto: confirm or edit: how AI-written changes were reviewed before committing, e.g.
  reading the diff.)*
- Only numbers that we measured are reported in `README.md`.

## 6. Feride Skender's AI use

> **PLACEHOLDER: to be completed by Feride.**
> Tools used, what they were used for, which parts received substantial help (for example in
> `src/agents/search.py` and `src/llm/job_chooser.py`), what was done independently, and how
> the AI output was checked.
