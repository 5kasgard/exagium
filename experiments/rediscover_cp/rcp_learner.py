"""Horn-rule learner for experiments/rediscover_cp (the file a worker may change).

train() must return exactly the rules that rcp_reference.train() returns for the same (B, y, C, h): same rules, same order.
rcp_reference.py says what the rules mean and how ties are broken. As it stands, train() is the reference search itself,
which is correct but slow: at 3,800 rows, 256 input bits, 10 classes and 32 rules it runs for many hours.
"""
import numpy as np

from rcp_reference import H, candidates, predict  # noqa: F401  shared meaning of rules and predictions


def train(B, y, C, h=None):
    """Return the rules, in the order they were added."""
    h = H if h is None else h
    B = np.asarray(B, dtype=bool)
    y = np.asarray(y)
    nb = B.shape[1]
    n = B.shape[0]
    default = int(np.bincount(y, minlength=C).argmax())

    # Precompute candidate data: head class and rows where body holds
    cands = candidates(nb, C)
    cand_bodies = []
    cand_heads = []
    cand_head_class = []
    cand_rows = []
    for body, head in cands:
        cand_bodies.append(body)
        cand_heads.append(head)
        hc = head - nb
        cand_head_class.append(hc)
        if len(body) == 1:
            mask = B[:, body[0]]
        else:
            mask = B[:, body[0]] & B[:, body[1]]
        cand_rows.append(np.flatnonzero(mask))

    rules = []
    lowest_true = np.full(n, C, dtype=np.uint16)
    current_pred = np.full(n, default, dtype=int)
    best = int((current_pred == y).sum())

    while len(rules) < h:
        max_score = best
        pick_idx = -1
        # Local references for speed
        cand_rows_local = cand_rows
        cand_head_class_local = cand_head_class
        lowest_true_local = lowest_true
        current_pred_local = current_pred
        y_local = y
        for i in range(len(cands)):
            rows = cand_rows_local[i]
            if rows.size == 0:
                continue
            hc = cand_head_class_local[i]
            lt_rows = lowest_true_local[rows]
            cp_rows = current_pred_local[rows]
            y_rows = y_local[rows]
            new_lt = np.minimum(lt_rows, hc)
            delta = np.count_nonzero(new_lt == y_rows) - np.count_nonzero(cp_rows == y_rows)
            score = best + delta
            if score > max_score:
                max_score = score
                pick_idx = i
        if pick_idx == -1:
            break
        rules.append([cand_bodies[pick_idx], cand_heads[pick_idx]])
        rows = cand_rows[pick_idx]
        hc = cand_head_class[pick_idx]
        new_lt = np.minimum(lowest_true[rows], hc)
        lowest_true[rows] = new_lt
        current_pred[rows] = new_lt
        best = max_score
    return rules
