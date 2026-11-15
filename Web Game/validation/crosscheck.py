"""Cross-check the Web Game: run combos through the web's run_game, then verify each game independently."""
import argparse, contextlib, io, itertools, json, sys, time
from multiprocessing import Pool

from pathlib import Path
APP = str(Path(__file__).resolve().parents[1] / "app.py")      # Web Game/app.py
src = open(APP).read()
NS = {"__file__": APP}
exec(compile(src[:src.index("# ---- Page")], "app.py", "exec"), NS)   # the web's functions, unchanged
pa = NS["pa"]
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from src.agents.search import ALGORITHMS, PARTNER_MODELS
from src.agents.partner_models import PlanRecognitionPartner

captured = {}
_play = pa.play
def spy_play(args, team):                     # see exactly what the web passed to the game
    captured["team"] = team
    captured["traj"] = _play(args, team)
    return captured["traj"]
pa.play = spy_play

PARTNER_CLASS = {"stay": PARTNER_MODELS["stay"], "continue": PARTNER_MODELS["continue"], "recognize": PlanRecognitionPartner}

def check(combo):
    layout, a0, a1, partner, conv, horizon = combo
    args = argparse.Namespace(layout=layout, team="search+search", algo0=a0, algo1=a1, partner=partner,
                              convention=conv, llm_model=None, horizon=horizon, gif=None)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        r = NS["run_game"](args)
    traj, team = captured["traj"], captured["team"]
    errors = []
    # 1. parameters reached the agents
    for i, algo in ((0, a0), (1, a1)):
        ag = team.agents[i] if hasattr(team, "agents") else (team.a0, team.a1)[i]
        if ag.search is not ALGORITHMS[algo]: errors.append(f"chef{i} algo")
        if not isinstance(ag.partner_model, PARTNER_CLASS[partner]): errors.append(f"chef{i} partner")
        if ag.use_convention != conv: errors.append(f"chef{i} convention")
        if ag.agent_index != i: errors.append(f"chef{i} index")
    # 2. layout and horizon
    mdp = OvercookedGridworld.from_layout_name(layout)
    states, actions, rewards = traj["ep_states"][0], traj["ep_actions"][0], traj["ep_rewards"][0]
    if team.agents[0].mdp.terrain_mtx != mdp.terrain_mtx: errors.append("layout terrain")
    if len(actions) != horizon: errors.append(f"horizon {len(actions)}")
    if not states[0].time_independent_equal(mdp.get_standard_start_state()): errors.append("start state")
    # 3. replay every step with a fresh copy of the layout's rules
    deliveries, bad_soups = 0, 0
    for t, joint in enumerate(actions):
        if any(a not in Action.ALL_ACTIONS for a in joint): errors.append(f"illegal action t={t}"); break
        nxt, info = mdp.get_state_transition(states[t], tuple(joint))
        rew = sum(info["sparse_reward_by_agent"])
        if t + 1 < len(states) and not nxt.time_independent_equal(states[t + 1]):
            errors.append(f"replay differs t={t}"); break
        if rew != rewards[t]: errors.append(f"reward differs t={t}"); break
        for i in (0, 1):
            if info["sparse_reward_by_agent"][i]:
                deliveries += 1
                soup = states[t].players[i].held_object
                if not (soup and soup.name == "soup" and soup.is_ready and sorted(soup.ingredients) == ["onion"] * 3):
                    bad_soups += 1
    if bad_soups: errors.append(f"{bad_soups} invalid soups")
    # 4. the web's numbers match the trajectory
    score = sum(rewards)
    if r["score"] != score or traj["ep_returns"][0] != score: errors.append("score")
    if r["soups"] != deliveries or score != 20 * deliveries: errors.append("soups")
    nodes = [sum(s["agent_infos"][c]["nodes"] for s in traj["ep_infos"][0]) for c in (0, 1)]
    if r["nodes"] != nodes: errors.append("nodes")
    last = r["log"].splitlines()[-1].split("|")[3].split()[0]
    if int(last) != score: errors.append("log score")
    return {"combo": combo, "score": score, "soups": deliveries, "nodes": nodes,
            "secs": round(time.perf_counter() - t0, 1), "errors": errors}

if __name__ == "__main__":
    algos = ["bfs", "dls", "ids", "astar", "greedy"]
    combos = [(l, a0, a1, p, c, 200) for l, a0, a1, p, c in itertools.product(
        ["cramped_room", "forced_coordination"], algos, algos, ["stay", "continue", "recognize"], [False, True])]
    combos += [(l, "astar", "astar", "recognize", False, h) for l in ["cramped_room", "forced_coordination"] for h in (50, 1000)]
    combos += [("forced_coordination", "ids", "ids", "stay", True, 1000)]       # the user's screenshot run
    if len(sys.argv) > 1: combos = combos[:int(sys.argv[1])]
    import json as _j, os as _o
    done = {tuple(_j.loads(l)["combo"]) for l in open("results.jsonl")} if _o.path.exists("results.jsonl") else set()
    combos = [c for c in combos if tuple(c) not in done]
    combos.sort(key=lambda c: c != ("forced_coordination", "ids", "ids", "stay", True, 1000))  # user's run first
    print(len(done), "already done;", len(combos), "to run", flush=True)
    with Pool(2) as pool, open("results.jsonl", "a") as out:
        for i, res in enumerate(pool.imap_unordered(check, combos), 1):
            out.write(json.dumps(res) + "\n"); out.flush()
            if res["errors"]: print("FAIL", res, flush=True)
            if i % 25 == 0: print(f"{i}/{len(combos)} done", flush=True)
    print("finished")
