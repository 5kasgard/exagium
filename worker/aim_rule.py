"""P42 step 1b: pure grow/prune rule for the aim scores.

PRUNE_AFTER is the fixed number of plans after the bar before a kind that does not beat the bar is pruned.
It is a constant so the rule is auditable and not a hidden parameter.
"""
PRUNE_AFTER = 5


def grow_order(kinds):
    """Sort kinds by expected measured results per free-compute hour, descending; ties by kind name.

    kinds: list of dicts with keys 'name' (str), 'expected_measured_results' (float), 'free_compute_hours' (float).
    Returns a list of kind names in the sorted order.
    """
    def key(k):
        ev = k.get('expected_measured_results', 0) or 0
        fc = k.get('free_compute_hours', 0) or 0
        rate = ev / fc if fc > 0 else float('inf')
        return (-rate, k['name'])
    return [k['name'] for k in sorted(kinds, key=key)]


def prune_status(kind, plans_after_bar, beat_bar, new_outside_evidence):
    """Return 'grow', 'watch', or 'wake' for a kind.

    - 'grow'  while beat_bar is true, or plans_after_bar < PRUNE_AFTER
    - 'watch' once plans_after_bar >= PRUNE_AFTER and beat_bar is false
    - 'wake'  only when new_outside_evidence is true (same sense as backlog.py wake)
    """
    if new_outside_evidence:
        return 'wake'
    if beat_bar:
        return 'grow'
    if plans_after_bar >= PRUNE_AFTER:
        return 'watch'
    return 'grow'
