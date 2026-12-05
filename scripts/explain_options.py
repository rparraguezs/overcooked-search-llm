"""Explain every option of scripts/play_agents.py in plain words.

`python scripts/play_agents.py --help` gives a one-line summary per option. This script gives
the full explanation: what each option does, what every value means, the default, an example,
and the AIMA 4th edition concept behind it.

Usage (from the project folder):
    python scripts/explain_options.py              # all options
    python scripts/explain_options.py partner      # one option (with or without the leading --)
    python scripts/explain_options.py --list       # option names only

Keep this file in sync with parse_args() in scripts/play_agents.py when options change.
"""

import sys
import textwrap

OPTIONS = {
    "layout": {
        "summary": "Which kitchen the two chefs play in.",
        "values": {
            "cramped_room": "Small shared kitchen; both chefs reach everything. Coordination is about "
                            "not blocking each other (low-coordination control layout).",
            "forced_coordination": "Chefs are separated by a counter; every soup needs handoffs, "
                                   "neither can finish alone (high-coordination layout).",
        },
        "default": "cramped_room",
        "example": "python scripts/play_agents.py --layout forced_coordination",
        "theory": "Layouts from Carroll et al. (2019), Section 4.1 and Fig. 3.",
    },
    "team": {
        "summary": "Who plays in the two chef slots.",
        "values": {
            "search+search": "Two SearchAgents (v1, or v2 with --partner recognize --convention).",
            "search+llm": "Chef 0 is a SearchAgent, chef 1 is the move-level LLM partner (GPT "
                          "picks one of the six moves every step).",
            "llm+llm": "Two move-level LLM partners.",
            "search+hybrid-test": "Chef 0 is a SearchAgent, chef 1 is the hybrid agent with a "
                                  "fake chooser that always takes the first feasible HLA (the "
                                  "search chef's own choice). No GPT, no API key, no cost: used "
                                  "to check that the hybrid plays like search+search.",
            "search+hybrid": "Chef 0 is a SearchAgent, chef 1 is the hybrid agent (v3): GPT "
                             "chooses the next HLA from the feasible ones, A* refines it into "
                             "moves. Needs .env (or FAKE_GPT=1 for a free test run).",
            "hybrid+hybrid": "Two hybrid agents, each with its own GPT chooser (v3).",
        },
        "default": "search+search",
        "example": "python scripts/play_agents.py --team search+hybrid --partner recognize "
                   "--convention --layout forced_coordination",
        "theory": "Multiagent environment with a common goal (AIMA 18.1.2). The hybrid teams use "
                  "hierarchical planning (AIMA 11.4): GPT chooses a high-level action (HLA) "
                  "among those whose preconditions hold, and A* refines it into primitive "
                  "moves; a new HLA is chosen only when the current one is done, no longer "
                  "applicable or stuck (execution monitoring, AIMA 11.5.3).",
    },
    "algo0": {
        "summary": "Search algorithm used by chef 0 to plan the path to its current job.",
        "values": {
            "bfs": "Breadth-first search: explores level by level; optimal when every move costs 1.",
            "dls": "Depth-limited search: dives down one branch first; finds A plan, not the shortest.",
            "ids": "Iterative deepening: DLS with limits 1, 2, 3...; optimal like BFS, less memory.",
            "astar": "A*: expands the smallest f = g + h; optimal with an admissible heuristic.",
            "greedy": "Greedy best-first: expands the smallest h only; fast, not guaranteed optimal.",
        },
        "default": "astar",
        "example": "python scripts/play_agents.py --algo0 astar --algo1 bfs",
        "theory": "Uninformed search (AIMA 3.4) and informed search (AIMA 3.5); heuristic = "
                  "Manhattan distance (AIMA 3.6). Ignored if chef 0 is an LLM.",
    },
    "algo1": {
        "summary": "Search algorithm used by chef 1. Same values as --algo0.",
        "values": {"bfs | dls | ids | astar | greedy": "See --algo0."},
        "default": "astar",
        "example": "python scripts/play_agents.py --algo1 greedy",
        "theory": "Mixed teams (e.g. A* + BFS) test which algorithm makes the best partner. "
                  "Ignored if chef 1 is an LLM.",
    },
    "partner": {
        "summary": "How each search agent predicts the OTHER chef's moves inside its search "
                   "(the partner model). The simulator needs both chefs' moves at every step.",
        "values": {
            "stay": "The partner never moves. Simplest baseline; causes the Cramped Room deadlock "
                    "when both chefs want the same tile.",
            "continue": "The partner repeats its last move for 2 steps, then stays.",
            "recognize": "Plan recognition: infers the partner's target from what it holds, the pot "
                         "status and whether it got closer to a target; predicts it keeps moving "
                         "there. Best so far (6 soups in Cramped Room).",
        },
        "default": "stay",
        "example": "python scripts/play_agents.py --partner recognize",
        "theory": "Joint actions (AIMA 18.1.3); plan recognition (AIMA 18.1.4).",
    },
    "convention": {
        "summary": "Apply the convention 'lowest index wins ties' inside each search: when both "
                   "chefs would move into the same tile, or swap, chef 0 goes and chef 1 yields.",
        "values": {
            "(flag present)": "Convention on. With --partner recognize, chef 1 also yields to any "
                              "plausible move of chef 0 when the partner's plan is ambiguous.",
            "(flag absent)": "Convention off (default).",
        },
        "default": "off",
        "example": "python scripts/play_agents.py --partner recognize --convention",
        "theory": "A convention is 'any constraint on the selection of joint plans' (AIMA 18.1.4).",
    },
    "llm-model": {
        "summary": "Name of the LLM model, for teams that include an LLM.",
        "values": {"<model name>": "For example gpt-4o. Ignored for search+search."},
        "default": "OPENAI_MODEL from the .env file",
        "example": "python scripts/play_agents.py --team search+llm --llm-model gpt-4o",
        "theory": "The LLM partner is a simple reflex agent: state in, action out (AIMA 2.4.2).",
    },
    "horizon": {
        "summary": "How many time steps the game lasts.",
        "values": {"<number>": "Each step both chefs make one move. One soup takes ~33-43 steps."},
        "default": "200",
        "example": "python scripts/play_agents.py --horizon 400",
        "theory": "The game ends after a fixed number of steps (Overcooked's horizon).",
    },
    "gif": {
        "summary": "Save the game as an animated GIF at this path.",
        "values": {"<file path>": "For example results/game.gif (results/ is ignored by git)."},
        "default": "no GIF",
        "example": "python scripts/play_agents.py --partner recognize --gif results/recognize.gif",
        "theory": "Drawn with Overcooked-AI's StateVisualizer.",
    },
}


WIDTH = 92   # wrap long text to this many characters


def wrap(text, first, rest):
    """Wrap `text`, starting with prefix `first` and indenting the next lines with `rest`."""
    return textwrap.fill(text, width=WIDTH, initial_indent=first, subsequent_indent=rest)


def explain(name):
    info = OPTIONS[name]
    lines = [f"--{name}", wrap(info["summary"], "  ", "  "), "", "  Values:"]
    width = max(len(v) for v in info["values"])
    for value, meaning in info["values"].items():
        lines.append(wrap(meaning, f"    {value:<{width}}  ", " " * (width + 6)))
    lines += ["",
              wrap(info["default"], "  Default:  ", " " * 12),
              f"  Example:  {info['example']}",
              wrap(info["theory"], "  Theory:   ", " " * 12), ""]
    return "\n".join(lines)


def main():
    args = [a.lstrip("-") for a in sys.argv[1:]]
    if args == ["list"]:
        print("\n".join(f"--{n}" for n in OPTIONS))
        return
    if args and args[0] in ("h", "help"):
        print(__doc__)
        return
    names = args or list(OPTIONS)
    unknown = [n for n in names if n not in OPTIONS]
    if unknown:
        sys.exit(f"Unknown option(s): {', '.join(unknown)}. "
                 f"Known: {', '.join('--' + n for n in OPTIONS)}")
    print("Options of scripts/play_agents.py\n")
    for n in names:
        print(explain(n))


if __name__ == "__main__":
    main()
