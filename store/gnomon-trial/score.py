"""Score one arm's answers against the fixed key (pure script, no model)."""


def _normalize(obj):
    """Normalize like answers.py does: tuples to lists, sort keys in dicts."""
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, list):
        return [_normalize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in sorted(obj.items())}
    return obj


def score(arm_answers, key):
    """
    Compare arm_answers dict against the key from answers.json.

    Returns: {correct, wrong, unanswered, per_question}
    - correct: number of questions where arm answer matches key exactly
    - wrong: number of questions where arm answer exists but doesn't match
    - unanswered: number of questions where arm has no answer
    - per_question: dict of qid -> "correct"|"wrong"|"unanswered"
    """
    correct = wrong = unanswered = 0
    per_question = {}

    for qid, key_val in key.items():
        if qid not in arm_answers:
            unanswered += 1
            per_question[qid] = "unanswered"
        else:
            arm_val = _normalize(arm_answers[qid])
            key_val_norm = _normalize(key_val)
            if arm_val == key_val_norm:
                correct += 1
                per_question[qid] = "correct"
            else:
                wrong += 1
                per_question[qid] = "wrong"

    return {
        "correct": correct,
        "wrong": wrong,
        "unanswered": unanswered,
        "per_question": per_question
    }
