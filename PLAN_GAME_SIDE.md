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
- [x] Step 1: `SearchAgent` class (`src/agents/search_agent.py`)
- [x] Step 2: Play a full game with `AgentPair` (`scripts/play_agents.py`)
- [x] Delivered to `main` (2026-11-14, commit `d5fb05f`): `search_agent.py` + `play_agents.py` only;
      sandboxes, GIFs and this plan stay on `sandbox/solo-chef`
- [x] Step 3: Fix the two failures found in the sandbox (A deadlock ✅; B dish rule ✅)
- [x] Delivered to `main` (2026-11-14, commit `7e95aef`): conflict resolution + explain_options
- [ ] Step 4: Experiment runner and results table
- [ ] Step 5: Progress package for Sunday

---

## Step 1: `SearchAgent` class

**File:** `src/agents/search_agent.py` (new)

**Course concepts:** agent function (AIMA ch. 2), problem formulation and search (ch. 3).

To decide together:

- [x] **1a** `__init__(search, partner_model, max_nodes=5000, depth_limit=25)`: objects, not names;
      each agent gets its own partner-model object; `super().__init__()` called last
- [x] **1b** `action(state)`: observe partner → `choose_subtask` → `successors` → search →
      first move of the plan (replan every step)
- [x] **1c** Empty plan or no plan → `Action.STAY`; a `"wait"` job → `STAY` without searching
- [x] **1e** `step_info` with 5 keys on every return: `job`, `found`, `plan_length`, `nodes`,
      `time` (stored by Overcooked in `ep_infos`)
- [x] **1d** `reset()` calls `self.partner_model.reset()`: the partner model's memory is the
      only per-game state; settings (algorithm, limits) are kept. Works because
      `super().__init__()` is the last line of `__init__`
- [x] Partner move in the search: `partner_model.predict(s, other, depth)` with
      `depth = s.timestep - state.timestep`; joint action ordered (chef 0, chef 1)
- [x] `partner_model.observe(state, other)` on the REAL state at the start of every step,
      before the `"wait"` early return

**Done when:** one `SearchAgent` returns a legal action from the start state of both layouts.

First check (2026-11-14): `SearchAgent + SearchAgent` (A*, StayPartner) plugged into
`AgentPair` ran 60 steps on both layouts without errors. Cramped Room scored 20; Forced
Coordination 0 (the dish-on-counter rule, Step 3).

## Step 2: Play a full game

**File:** `scripts/play_agents.py` (new)

Decisions:

- [x] Command-line options: `--layout`, `--team` (search+search, search+llm, llm+llm),
      `--algo0`, `--algo1`, `--partner`, `--llm-model`, `--horizon`, `--gif`
- [x] **2a** `build_team`: `search+search` builds two `SearchAgent`s, each with its own
      algorithm and its OWN partner-model object; LLM teams stop with a clear message until
      Feride's LLM agent exists
- [x] **2b** `play`: `OvercookedGridworld.from_layout_name` + `OvercookedEnv.from_mdp(horizon)`
      + `env.get_rollouts(team, num_games=1)` (Overcooked runs the loop, not our script)
- [x] **2c** `print_summary`: one line per time step with each chef's type, action and nodes
      expanded, plus the running score; final team score at the end
- [x] **2d** `save_gif`: Overcooked's `StateVisualizer`, headless pygame (SDL dummy drivers)

**Done when:** `SearchAgent + SearchAgent` play 200 steps on both layouts and a GIF is saved.

Result (2026-11-14, Cramped Room, A* + A*, partner `stay`, 200 steps): **20 points (1 soup)**.
Verified again from a fresh clone of `main`, on Forced Coordination with `--algo1 bfs`, and
with `--team search+llm` (clean "not available yet" message). What the step log shows:

| Steps | What happens | Meaning |
|---|---|---|
| 0–17 | Onions fetched and potted | Cooperation works |
| 3–5, 7–9, 11–12, 16–17 | One chef's search hits 5,000 nodes, then STAY | **Failed searches**: the costliest steps of the game |
| 18–32 | Both STAY, 0 nodes | Soup cooking: `wait` job, no search (normal) |
| 36 | +20 | First soup delivered |
| 40–199 | Chef 0 →, chef 1 ←, 8 nodes each, forever | **Deadlock** (Failure A) |

## Step 3: Fix the two failures found in the sandbox

**Failure A: Deadlock in Cramped Room.** Both chefs predict the other will STAY, step into
the same tile in front of the pot, collide, and repeat forever.

- [x] Understand the failed 5,000-node searches: with partner model `stay`, the partner standing
      on the only tile in front of the pot is imagined frozen there forever, so the goal is
      unreachable in the search (resolves when it leaves; costs 5,000 nodes per step)
- [x] Decision: joint actions (AIMA 18.1.3) + convention "lowest index wins ties" (18.1.4),
      with the partner predicted by **plan recognition** (18.1.4), which also works with the LLM
- [x] Implemented (WIP): `src/agents/partner_models.py` (`PlanRecognitionPartner`: held item
      -> candidate targets; distance before vs now -> recognized target; predict one step
      toward it, face it, INTERACT); `SearchAgent(use_convention=True)` (chef 1 may not take a
      contested tile; chef 0 assumes chef 1 yields); `play_agents.py --partner recognize --convention`

  Results, 200 steps, A* + A*:

  | Layout | Partner model | Convention | Score | Total nodes | 5,000-node failures |
  |---|---|---|---|---|---|
  | Cramped Room | stay | no | 20 | 51,725 | 8 |
  | Cramped Room | recognize | no | 20 | 10,662 | 1 |
  | Cramped Room | stay | yes | 20 | 51,708 | 8 |
  | Cramped Room | recognize | yes | **0** | 6,351 | 0 |
  | Forced Coordination | stay / recognize / recognize+convention | | 0 | ~500 | 0 |

  Findings: plan recognition cuts search effort ~5x and removes almost all failed searches.
  With the convention, a new **"politeness" livelock** appears: chef 0's goal test for
  `put_onion_in_pot` (hands empty AND pot total increased) is satisfied in its imagination by
  chef 1's onion plus chef 0 dropping its own onion on a counter, so chef 0 waits for chef 1,
  while chef 1 predicts chef 0 is going first and yields. Two causes:
  1. Goal-test loophole in `job_put_onion_in_pot` (Feride's code): credits the partner's onion.
  2. Inconsistent predictions: each chef predicts the other goes first.
- [x] Goal-test loophole closed locally: `SearchAgent._own_goal` (only our own onion counts);
      to discuss with Feride whether it moves into `search.py`
- [x] Conflict definition fixed: the convention applies only when BOTH chefs move
- [x] Re-test (Cramped Room, A* + A*, 200 steps): **recognize = 100 points (5 soups), no stuck
      period** (deadlock solved); recognize + convention = 80 (stuck from step 143:
      inconsistent predictions when a chef stands still); stay = 20. Search effort rose with
      recognition (181,787 nodes, 36 failed searches). Details in README "Conflict Resolution
      Design". Forced Coordination still 0 (dish rule).
- [x] **Option A:** candidate targets use pot status (empty hands -> pot only if full and
      idle; dish pile only if a soup is coming; onion piles only if a pot needs onions)
- [x] **Option B:** when recognition is ambiguous (partner did not move, or tied targets),
      `possible_moves` lists the first step toward every plausible target and chef 1 yields
      to any conflicting one (AIMA 18.1.4 "unambiguously"; set of outcomes as RESULTS, 4.3)
- [x] Re-test (Cramped Room, A* + A*, 200 steps): **recognize = 120 (6 soups), 12,008 nodes,
      2 failed searches; recognize + convention = 120, 11,828 nodes, 2 failures, no stuck
      period.** Search effort ~15x lower than before option A. **Failure A (deadlock) solved.**
- [ ] Decide whether to keep the convention (no effect in Cramped Room now)
- [x] Tested `--partner continue` with the current agent: **0 points**, stuck from about step 7
      (193 steps). Kept as an option for now; **to discuss with Feride** (second baseline or remove)
- [ ] Choose the fix (options: tie-break or convention, better partner model, joint
      planning, task allocation, stuck detection) and justify it with course concepts
- [ ] Implement it and confirm the deadlock is gone

**Failure B: Dish never collected in Forced Coordination.** `choose_subtask` counts a dish
lying on a counter as "taken", so the chef who can reach the pots never picks it up.

- [x] Rule decided: an empty-handed chef gets `get_dish` (dish pile or reachable counter) if
      it can reach a pot with a soup cooking or ready and no chef holds a dish or soup
      (jobs must be achievable from the chef's own area; cf. applicable actions, AIMA 3.1)
- [x] Implemented as a local override (`SearchAgent._dish_rule`); **to discuss with Feride**
      whether it moves into `choose_subtask`
- [x] Confirmed: Forced Coordination **0 -> 100 points (5 soups)** with every partner model;
      Cramped Room unchanged (recognize = 120)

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
| 2026-11-14 | `SearchAgent` receives objects (search function, partner model), not names | Flexible; any partner model can be injected |
| 2026-11-14 | Search failure or empty plan → STAY | Safe; the agent replans next step |
| 2026-11-14 | Every step returns the same 5-key `step_info` | Lets Step 4 read metrics without special cases |
| 2026-11-14 | `reset()` only clears the partner model | It is the agent's only per-game memory |
| 2026-11-14 | Separate algorithm per chef (`--algo0`, `--algo1`) | Mixed teams are needed to find the best partner algorithm |
| 2026-11-14 | `--team` option with LLM teams stubbed | `play_agents.py` becomes the single entry point; Feride adds `search+llm` |
| 2026-11-14 | Only `search_agent.py` + `play_agents.py` go to `main` | Deliverable code only; sandboxes are learning references |
| 2026-11-14 | Step 3 starts with the deadlock (A); dish rule (B) agreed with Feride first | A is on our side; B is in Feride's code |
| 2026-11-14 | Conflict resolution: plan recognition + joint actions + convention "lowest index wins ties" | AIMA 18.1.3–18.1.4; recognition also works with the LLM partner |
| 2026-11-14 | Stricter `put_onion_in_pot` goal test kept in our code for now | Avoid editing Feride's file before agreeing; document and discuss |
| 2026-11-14 | Plan recognition uses pot status (A) and yields on ambiguity (B) | Fixes inconsistent predictions; AIMA 18.1.4 requires unambiguous plans |
| 2026-11-14 | Keep `--partner continue` for now | Possible second baseline (naive prediction); decide with Feride |
| 2026-11-14 | Corrected dish rule as a local override in `SearchAgent` | Fixes Forced Coordination without editing Feride's file before agreeing |
| | | |

## To discuss with Feride

- Dish rule: move the corrected rule (`SearchAgent._dish_rule`) into `choose_subtask`? (it fixed Forced Coordination: 0 -> 100)
- Move the stricter `put_onion_in_pot` goal check (`SearchAgent._own_goal`) into `search.py`?
- Keep `--partner continue` as a second baseline, or remove it from `play_agents.py`?
- Optional: move the job logic (`choose_subtask`, jobs) out of `search.py` into its own module

## Notes

- The sandboxes are references for learning, not the deliverable.
- AI assistance: check the course syllabus on what must be acknowledged in the submission.
