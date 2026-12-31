# Revisits: saved failures scored again after a constraint changed (runner/proposals/revisit.py)

Each row is a class of failure and the change that may undo it. The original record stays as it was; the revisit is in revisits/<name>/<key>/. 'On the front' = valid and not covered by any measured family or valid proposal today. Revisits do not enter arms.py's rewards.

| class | key | revisited | now valid | beats linear | on the front |
|---|---|---|---|---|---|
| repair | known_fix-arange-row-index-v3 | 334 | 239 | 60 | 1 |
| retry-segfault | retry-1 | 2 | 0 | 0 | 0 |

Waiting to be revisited: 124. Picks whose score job left no result: 0 (each tried again once).

On the front today: prop-46615160037-1
