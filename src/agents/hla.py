"""High-level actions (HLAs) and their preconditions (AIMA 4th ed., sections 11.1 and 11.4).
Mirrors the conditions of choose_subtask in search.py, but returns ALL applicable HLAs.
search.py is not modified."""


def feasible_subtasks(state, kitchen, our_chef):
    """Return the list of HLAs (NextAction jobs) whose preconditions hold for our_chef.
    Same order as choose_subtask, so the first item is the search chef's own choice."""
    raise NotImplementedError