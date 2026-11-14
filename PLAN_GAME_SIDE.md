# Plan: Game Side (Agent + Agent)

**Owner:** Roberto · **Partner:** Feride (LLM agent) · **Progress upload:** Sunday 2026-11-15

## Goal

A **playable cooperative game between two search agents** in Overcooked-AI, built on Feride's
search algorithms (`src/agents/search.py`), on both project layouts (Forced Coordination,
Cramped Room). It must be ready for Feride's LLM agent to take one of the two slots later.

## Work split

| Roberto (game side) | Feride (LLM side) |
|---|---|
| `SearchAgent` class, game runner, experiments, GIFs | LLM agent: state-to-text, prompts, OpenAI calls |
| Fixes needed for two search agents to cooperate | Her search code stays hers; rule changes agreed together |

**Shared contract:** both agents inherit from Overcooked's `Agent` and implement
`action(state) -> (action, info_dict)`. Then any agent can go in either slot of `AgentPair`.

## Status

- [x] Environment, README, smoke test, GIF viewer (`watch_episode.py`)
- [x] Learning sandboxes: `sandbox_solo_chef.py`, `sandbox_two_chefs.py` (reference only)
- [ ] Step 1: `SearchAgent` class
- [ ] Step 2: Play a full game with `AgentPair`
- [ ] Step 3: Fix the two failures found in the sandbox
- [ ] Step 4: Experiment runner and results table
- [ ] Step 5: Progress package for Sunday

---

## Step 1: `SearchAgent` class

**File:** `src/agents/search_agent.py` (new)

**Course concepts:** agent function (AIMA ch. 2), problem formulation and search (ch. 3).

To decide together:

- [ ] What `__init__` receives (algorithm? partner model? search limits?)
- [ ] What `action(state)` does each step, and what it returns when the search fails
- [ ] What goes in `info_dict` (job name, plan length, nodes expanded, time?)
- [ ] What `reset()` must clear between episodes
- [ ] How the partner's predicted move enters the search (depth = timestep difference)

**Done when:** one `SearchAgent` returns a legal action from the start state of both layouts.

## Step 2: Play a full game

**Files:** `scripts/play_agents.py` (new); `build_team()` in `scripts/watch_episode.py`

To decide together:

- [ ] Command-line options (layout, algorithm per chef, partner model, horizon)
- [ ] Use Overcooked's `AgentPair` + `env.get_rollouts` instead of our own loop
- [ ] What to print at the end (score, soups, per-chef info)

**Done when:** `SearchAgent + SearchAgent` play 200 steps on both layouts and a GIF is saved.

## Step 3: Fix the two failures found in the sandbox

**Failure A: Deadlock in Cramped Room.** Both chefs predict the other will STAY, step into
the same tile in front of the pot, collide, and repeat forever.

- [ ] Choose the fix (options: tie-break or convention, better partner model, joint
      planning, task allocation, stuck detection) and justify it with course concepts
- [ ] Implement it and confirm the deadlock is gone

**Failure B: Dish never collected in Forced Coordination.** `choose_subtask` counts a dish
lying on a counter as "taken", so the chef who can reach the pots never picks it up.

- [ ] Agree the rule change with Feride (it is in her code)
- [ ] Confirm soups are delivered in Forced Coordination

**Done when:** both layouts deliver soups with two search agents.

## Step 4: Experiment runner

**File:** `experiments/run_pairings.py` (new); outputs to `results/` (git-ignored)

**Course concepts:** completeness, optimality, time and space complexity (AIMA ch. 3).

To decide together:

- [ ] Pairings to run (same algorithm for both chefs? mixed?)
- [ ] Layouts × partner models × horizon × number of episodes (deterministic game: is one
      episode per setting enough?)
- [ ] Metrics: team score, soups, nodes expanded, planning time; optional per-chef
      contribution (subtask share, measurement only)
- [ ] Output format (CSV for the report, printed table for a quick look)

**Done when:** one command produces a results table for every pairing on both layouts.

## Step 5: Progress package for Sunday

- [ ] Results table from Step 4
- [ ] 2 GIFs (one per layout) showing the agents cooperating
- [ ] Short write-up: what works, the two failures and their fixes, what's next
- [ ] Interface note for Feride: how her LLM agent plugs into a slot
- [ ] Merge into `main` once Feride has reviewed (pull request)

## Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-10 | Single shared utility (team score), cooperative game | Professor's guidance |
| 2026-11-12 | Same situation at a different timestep = same search node (`StateKey`) | Feride's implementation |
| 2026-11-13 | Work split: Roberto game side, Feride LLM agent | Team meeting |
| | | |

## Notes

- The sandboxes are references for learning, not the deliverable.
- AI assistance: check the course syllabus on what must be acknowledged in the submission.
