"""P42 step 1b: pure grow/prune rule for the aim scores.

Two pure functions used by the aim worker to decide which kinds to grow and when to prune.
"""
PRUNE_AFTER = 5  # fixed number: after this many plans past the bar with no beat, the kind is watched


def grow_order(kinds):
    """Sort kinds by expected measured results per free-compute hour, descending.
    Ties broken by kind name (ascending) for determinism.
    Each kind dict must have 'name', 'measured_per_hour' (float), or we treat missing as 0.
    """
    def key(k):
        name = k.get('name', '')
        rate = k.get('measured_per_hour') or 0
        return (-rate, name)
    return sorted(kinds, key=key)


def prune_status(kind, plans_after_bar, beat_bar, new_outside_evidence):
    """Return 'grow', 'watch', or 'wake' for a kind.

    - 'grow'  while beat_bar is true OR plans_after_bar < PRUNE_AFTER
    - 'watch' once plans_after_bar >= PRUNE_AFTER AND beat_bar is false
    - 'wake'  only when new_outside_evidence is true (same sense as backlog.py wake),
              and the kind is currently 'watch'
    """
    if new_outside_evidence:
        # Only wake a watched kind; a growing kind stays 'grow'
        if plans_after_bar >= PRUNE_AFTER and not beat_bar:
            return 'wake'
    if beat_bar or plans_after_bar < PRUNE_AFTER:
        return 'grow'
    return 'watch'
