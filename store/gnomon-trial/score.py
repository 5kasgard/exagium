"""K552: blind scorer. Imports the fixed key's normaliser from answers.py (no second copy here).
Usage: python3 -I store/gnomon-trial/score.py arm.json   (arm: JSON map question id -> value)
Prints {"correct": n, "wrong": [ids]}. No network, no model call."""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

spec = importlib.util.spec_from_file_location("gnomon_answers", os.path.join(HERE, "answers.py"))
answers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(answers)
norm = answers.r4


def score(arm_path, key_path=os.path.join(HERE, "answers.json")):
    arm = json.load(open(arm_path))
    key = json.load(open(key_path))
    wrong = sorted(q for q in key if norm(arm.get(q)) != norm(key[q]))
    return {"correct": len(key) - len(wrong), "wrong": wrong}


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1])))
