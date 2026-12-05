# Run every simulation needed for the report and save the results to one CSV
# (results/experiments.csv, one row per game). Reuses build_team() and play() from play_agents.py.
#
# Usage (from the project folder)
#   python scripts/run_experiments.py --dry-run              # list the runs, run nothing
#   python scripts/run_experiments.py --no-gpt               # only teams that never call GPT
#   python scripts/run_experiments.py                        # everything (GPT teams cost money)
#   python scripts/run_experiments.py --versions v2 --layouts cramped_room --repeats 5
#   python scripts/run_experiments.py --no-gpt --gif                  # also save each game as a GIF
#
# The CSV is written in append mode, one row as soon as each game ends: an interrupted batch can
# be resumed by running the same command again (games already in the CSV are skipped; --force
# plays them again).

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # project folder
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from play_agents import build_team, play, find_gpt_chooser, save_gif

# ---- Experiment grid (edit here) ---------------------------------------------------------------
# One entry per version of the system. partner / convention are the play_agents.py options.
VERSIONS = [
    {"version": "v1", "partner": "stay", "convention": False,        # no coordination rules
     "teams": ["search+search", "search+llm", "llm+llm"]},
    {"version": "v2", "partner": "recognize", "convention": True,    # coordination rules
     "teams": ["search+search", "search+llm", "llm+llm"]},
    {"version": "v3", "partner": "recognize", "convention": True,    # hybrid LLM (GPT picks the HLA)
     "teams": ["search+search", "search+hybrid", "hybrid+hybrid"]},
]
LAYOUTS = ["cramped_room", "forced_coordination"]
ALGORITHM = "astar"                                   # both chefs
OUTPUT = ROOT / "results" / "experiments.csv"
GIF_FOLDER = "results/gifs"                           # --gif: one GIF per game (path in column "gif")

# CSV columns, in order
COLUMNS = ["version", "team", "layout", "horizon", "repeat", "partner", "convention",
           "score", "soups"]
for _k in (0, 1):
    COLUMNS += [f"chef{_k}_kind", f"chef{_k}_gpt_calls", f"chef{_k}_tokens",
                f"chef{_k}_invalid", f"chef{_k}_nodes"]
COLUMNS += ["seconds", "note", "timestamp", "gif"]


# ---- Which teams call GPT / use the search options ---------------------------------------------
def uses_gpt(team):
    """llm and hybrid chefs call GPT; search chefs never do."""
    return any(kind in ("llm", "hybrid") for kind in team.split("+"))

def uses_search_flags(team):
    """partner / convention only matter for search and hybrid chefs (llm+llm ignores them)."""
    return any(kind in ("search", "hybrid") for kind in team.split("+"))


# ---- Plan: the list of games to play -----------------------------------------------------------
# Two version entries that would play exactly the same game are merged into ONE simulation with
# several version labels: llm+llm in v1 and v2 (the search options do not matter for it), and
# search+search in v2 and v3 (same options). The game is played once and written once per label.
def plan(opts):
    sims = {}                                         # same-game key -> simulation
    for v in VERSIONS:
        if v["version"] not in opts.versions:
            continue
        for team in v["teams"]:
            if (opts.teams and team not in opts.teams) or (opts.no_gpt and uses_gpt(team)):
                continue
            repeats = opts.repeats if uses_gpt(team) else 1   # search+search is deterministic
            for layout in opts.layouts:
                for repeat in range(1, repeats + 1):
                    flags = (v["partner"], v["convention"]) if uses_search_flags(team) else None
                    key = (team, layout, repeat, flags)
                    sim = sims.setdefault(key, {"team": team, "layout": layout, "repeat": repeat,
                                                "labels": []})
                    sim["labels"].append(v)           # the versions this game stands for
    return list(sims.values())

def row_key(version, team, layout, horizon, repeat):
    """Identifies one CSV row (strings, as read back from the CSV)."""
    return (version, team, layout, str(horizon), str(repeat))

def read_rows():
    """All rows already in the CSV (empty list if there is no CSV yet)."""
    if not OUTPUT.exists():
        return []
    with open(OUTPUT, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---- Play one game and measure it ---------------------------------------------------------------
def make_args(sim, label, horizon, llm_model):
    """The same fields parse_args() in play_agents.py produces."""
    return argparse.Namespace(layout=sim["layout"], team=sim["team"], algo0=ALGORITHM,
                              algo1=ALGORITHM, partner=label["partner"],
                              convention=label["convention"], llm_model=llm_model,
                              horizon=horizon, gif=None)

def game_metrics(team, trajectories, seconds):
    """Score, soups and per-chef statistics from the step infos of game 0."""
    score = int(trajectories["ep_returns"][0])
    metrics = {"score": score, "soups": score // 20, "seconds": round(seconds, 2)}
    for k, kind in enumerate(team.split("+")):
        infos = [step["agent_infos"][k] for step in trajectories["ep_infos"][0]]
        gpt = any("tokens" in i for i in infos)       # llm / hybrid chefs report tokens
        search = any("nodes" in i for i in infos)     # search / hybrid chefs report nodes
        metrics[f"chef{k}_kind"] = kind
        metrics[f"chef{k}_gpt_calls"] = sum(i.get("tokens", 0) > 0 for i in infos) if gpt else ""
        metrics[f"chef{k}_tokens"] = sum(i.get("tokens", 0) for i in infos) if gpt else ""
        metrics[f"chef{k}_invalid"] = sum(bool(i.get("invalid")) for i in infos) if gpt else ""
        metrics[f"chef{k}_nodes"] = sum(i.get("nodes", 0) for i in infos) if search else ""
    return metrics

def hide_key(message):
    """Never show the API key, even inside an error message."""
    key = os.environ.get("OPENAI_API_KEY")
    return message.replace(key, "***") if key else message

def gif_path(version, team, layout, repeat):
    """Relative path of a game's GIF, e.g. results/gifs/v2_search-search_cramped_room_r1.gif"""
    return f"{GIF_FOLDER}/{version}_{team.replace('+', '-')}_{layout}_r{repeat}.gif"

def upgrade_header():
    """A CSV written before a column was added (e.g. "gif") gets the new header once:
    every old row is kept, the new columns stay empty. Otherwise appended rows would not line up."""
    if not OUTPUT.exists() or OUTPUT.stat().st_size == 0:
        return
    with open(OUTPUT, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames == COLUMNS:
            return
        rows = list(reader)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{OUTPUT.name}: header updated to the current columns ({len(rows)} rows kept)")

def write_row(row):
    """Append one row to the CSV (header first if the file is new), so nothing is lost."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    upgrade_header()
    new_file = not OUTPUT.exists() or OUTPUT.stat().st_size == 0
    with open(OUTPUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ---- Summary tables ------------------------------------------------------------------------------
def number(value):
    return float(value) if value not in ("", None) else 0.0

def summary(opts):
    """One table per version: rows = teams, columns = layouts.
    Cell: mean score (min-max if repeated) | mean GPT calls | mean tokens (both chefs)."""
    rows = [r for r in read_rows() if r["horizon"] == str(opts.horizon)]
    for v in VERSIONS:
        if v["version"] not in opts.versions:
            continue
        print(f"\n{v['version']}  (partner={v['partner']}, convention={v['convention']}, "
              f"horizon={opts.horizon})   cell = score [min-max] | GPT calls | tokens")
        print(f"  {'team':16s}" + "".join(f"{layout:>36s}" for layout in opts.layouts))
        for team in v["teams"]:
            cells = []
            for layout in opts.layouts:
                games = [r for r in rows if (r["version"], r["team"], r["layout"])
                         == (v["version"], team, layout)]
                if not games:
                    cells.append("-")
                    continue
                scores = [number(g["score"]) for g in games]
                calls = [number(g["chef0_gpt_calls"]) + number(g["chef1_gpt_calls"]) for g in games]
                tokens = [number(g["chef0_tokens"]) + number(g["chef1_tokens"]) for g in games]
                text = f"{sum(scores) / len(scores):.0f}"
                if len(games) > 1:
                    text += f" [{min(scores):.0f}-{max(scores):.0f}] n={len(games)}"
                cells.append(f"{text} | {sum(calls) / len(calls):.0f} | {sum(tokens) / len(tokens):.0f}")
            print(f"  {team:16s}" + "".join(f"{c:>36s}" for c in cells))


# ---- Main ----------------------------------------------------------------------------------------
def parse_options():
    p = argparse.ArgumentParser(description="Run the report's experiment grid into one CSV.")
    p.add_argument("--versions", nargs="+", default=[v["version"] for v in VERSIONS])
    p.add_argument("--layouts", nargs="+", default=LAYOUTS, choices=LAYOUTS)
    p.add_argument("--teams", nargs="+", default=None, help="only these teams (default: all)")
    p.add_argument("--repeats", type=int, default=3, help="games per GPT team (default 3)")
    p.add_argument("--horizon", type=int, default=200, help="time steps per game (default 200)")
    p.add_argument("--llm-model", default=None, help="default: OPENAI_MODEL in .env")
    p.add_argument("--dry-run", action="store_true", help="list the runs, play nothing")
    p.add_argument("--no-gpt", action="store_true", help="only teams that never call GPT")
    p.add_argument("--force", action="store_true", help="play again games already in the CSV")
    p.add_argument("--gif", action="store_true",
                   help=f"save each game as a GIF in {GIF_FOLDER}/ (path in the CSV column 'gif')")
    return p.parse_args()

def main():
    opts = parse_options()
    sims = plan(opts)

    # v3 GPT teams need a GPT chooser in src/llm/job_chooser.py; skip them if there is none yet
    if find_gpt_chooser() is None:
        skipped = [s for s in sims if "hybrid" in s["team"]]
        if skipped:
            print(f"Skipping {len(skipped)} hybrid game(s) (search+hybrid, hybrid+hybrid): "
                  f"src/llm/job_chooser.py has no chooser class with choose_subgoal() yet.")
        sims = [s for s in sims if "hybrid" not in s["team"]]

    existing = {row_key(r["version"], r["team"], r["layout"], r["horizon"], r["repeat"]): r
                for r in read_rows()}

    # Dry run: the list of games, which are already done, and how much GPT they could use
    if opts.dry_run:
        gpt_games, max_calls = 0, 0
        for s in sims:
            labels = "/".join(v["version"] for v in s["labels"])
            done = all(row_key(v["version"], s["team"], s["layout"], opts.horizon, s["repeat"])
                       in existing for v in s["labels"])
            gpt = uses_gpt(s["team"])
            gpt_chefs = sum(kind in ("llm", "hybrid") for kind in s["team"].split("+"))
            if gpt and (opts.force or not done):
                gpt_games += 1
                max_calls += gpt_chefs * opts.horizon      # at most one GPT call per chef per step
            print(f"  {labels:6s} {s['team']:16s} {s['layout']:20s} repeat {s['repeat']}"
                  f"{'  [GPT]' if gpt else ''}{'  (in CSV, skip)' if done and not opts.force else ''}")
        print(f"\n{len(sims)} game(s) planned; {gpt_games} GPT game(s) to play, "
              f"at most {max_calls} GPT calls (usually far fewer: answers are cached)")
        return

    for n, s in enumerate(sims, 1):
        labels = s["labels"]
        keys = {v["version"]: row_key(v["version"], s["team"], s["layout"], opts.horizon, s["repeat"])
                for v in labels}
        todo = labels if opts.force else [v for v in labels if keys[v["version"]] not in existing]
        title = f"[{n}/{len(sims)}] {'/'.join(v['version'] for v in labels)} {s['team']} " \
                f"{s['layout']} repeat {s['repeat']}"
        if not todo:
            print(f"{title}: already in the CSV, skipped")
            continue

        done = [v for v in labels if v not in todo]
        if done:      # the same game is already in the CSV under another label: copy it
            played_as = done[0]["version"]
            source = existing[keys[played_as]]
            metrics = {c: source.get(c, "") for c in COLUMNS if c.startswith("chef")
                       or c in ("score", "soups", "seconds", "gif")}     # same game -> same GIF
        else:         # play it once, with the options of the first label
            played_as = labels[0]["version"]
            try:
                args = make_args(s, labels[0], opts.horizon, opts.llm_model)
                team = build_team(args)
                start = time.perf_counter()
                trajectories = play(args, team)
                metrics = game_metrics(s["team"], trajectories, time.perf_counter() - start)
            except (Exception, SystemExit) as error:   # e.g. no API access: report, go on
                print(f"{title}: FAILED ({type(error).__name__}: {hide_key(str(error))})")
                continue
            # --gif: draw THIS game (same trajectories as the metrics); all its labels share the file
            metrics["gif"] = ""
            if opts.gif:
                path = gif_path(played_as, s["team"], s["layout"], s["repeat"])
                try:
                    args.gif = str(ROOT / path)
                    save_gif(args, trajectories)
                    metrics["gif"] = path
                except Exception as error:      # the result is still written, without a GIF
                    print(f"{title}: GIF not saved ({type(error).__name__}: {error})")

        for v in todo:
            # note: empty for the row of the game actually played, else where its numbers come from
            note = "" if v["version"] == played_as else f"same game as {played_as}"
            row = dict(metrics, version=v["version"], team=s["team"], layout=s["layout"],
                       horizon=opts.horizon, repeat=s["repeat"], partner=v["partner"],
                       convention=v["convention"], note=note,
                       timestamp=datetime.now().isoformat(timespec="seconds"))
            write_row(row)
            existing[keys[v["version"]]] = {k: str(x) for k, x in row.items()}
        print(f"{title}: score {metrics['score']} ({metrics['seconds']} s) -> "
              f"{', '.join(v['version'] for v in todo)}")

    print(f"\nResults: {OUTPUT}")
    summary(opts)


if __name__ == "__main__":
    main()
