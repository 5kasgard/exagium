"""Score an arm's answers against the fixed key (pure script, no model)."""
import json


def _norm(v):
    """Normalise a value for exact comparison: JSON with sorted keys."""
    return json.dumps(v, sort_keys=True, default=list)


def score(arm_answers, key):
    """
    Score arm_answers against key.

    Args:
        arm_answers: dict of question_id -> answer (or missing key)
        key: dict of question_id -> canonical answer (from answers.json)

    Returns:
        dict with keys: correct, wrong, unanswered, per_question
        per_question maps question_id -> "correct" | "wrong" | "unanswered"
    """
    correct = wrong = unanswered = 0
    per_question = {}

    for qid, expected in key.items():
        norm_expected = _norm(expected)
        if qid not in arm_answers:
            per_question[qid] = "unanswered"
            unanswered += 1
        else:
            norm_got = _norm(arm_answers[qid])
            if norm_got == norm_expected:
                per_question[qid] = "correct"
                correct += 1
            else:
                per_question[qid] = "wrong"
                wrong += 1

    return {"correct": correct, "wrong": wrong, "unanswered": unanswered, "per_question": per_question}
