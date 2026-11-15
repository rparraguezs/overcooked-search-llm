# Web Game cross-check (2026-11-14)

Validates that the Web Game plays according to the parameters chosen in the setup bar and the
rules of the layout. Every game is run through the web's own `run_game` (from `app.py`, unchanged),
then verified independently.

## Checks per game

1. **Parameters** – each chef uses the selected algorithm, partner model, convention and agent index.
2. **Layout** – terrain matches the layout; the game starts at the standard start state and lasts exactly `horizon` steps.
3. **Rules** – the game is replayed on a fresh MDP: every next state and reward matches, every action is legal, every delivery is a ready 3-onion soup.
4. **Web output** – score, soups, nodes and the log's final score match the trajectory.

## Coverage

305 games: 2 layouts × 5 algo0 × 5 algo1 × 3 partners × convention on/off at horizon 200 (300),
plus astar/astar/recognize at horizons 50 and 1000 on both layouts, plus the screenshot run
(forced_coordination, ids/ids, stay, convention, 1000).

## Result: 305 / 305 passed, 0 failures

Mean score at horizon 200 (25 algorithm pairs each):

| Layout | Partner | No convention | Convention |
|---|---|---:|---:|
| cramped_room | stay | 19.2 | 19.2 |
| cramped_room | continue | 3.2 | 3.2 |
| cramped_room | recognize | 57.6 | 55.2 |
| forced_coordination | stay / continue / recognize | 64.0 | 64.0 |

Long runs (horizon 1000): screenshot run → 520 (26 soups), reproduced; astar/astar/recognize →
520 on forced_coordination, 620 on cramped_room.

## Observations to discuss

1. On forced_coordination, partner model and convention change nothing (identical scores).
2. `dls` scores 0 in every game where both chefs use it (depth limit likely too shallow).
3. `continue` is nearly useless on cramped_room (mean 3.2).
4. Node counts are not exactly reproducible: the screenshot run expanded 4,854 / 2,490 nodes in
   the web, 4,508 / 2,457 here, with the same score (possible tie-breaking or time-based limit).

## Files

- `crosscheck.py` – the validation script. Run from this folder with the project venv:
  `python crosscheck.py` (all 305 games, ~2.5 h; resumes from `results.jsonl` if present;
  `python crosscheck.py N` runs only the first N).
- `results.jsonl` – one line per game: combo `[layout, algo0, algo1, partner, convention, horizon]`,
  score, soups, nodes per chef, seconds, errors (empty = passed).
