"""Job selection by the LLM (owner: Feride).

Interface:
    choose_subgoal(state, feasible) -> (subgoal_name, info)
    - feasible: names of the HLAs whose preconditions hold right now; choose only from it.
    - Return one name from feasible. If GPT's answer is not in feasible, return None and
      set info["invalid"] = True (the agent then applies its fallback).
    - info must include "tokens" (0 if no API call) and "invalid".
    - Called only when the previous HLA finished or got stuck, not every step.
    - Keep memory (own recent jobs, partner's recent moves/jobs) inside the class; clear it in reset().
"""