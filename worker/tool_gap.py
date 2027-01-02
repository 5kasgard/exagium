"""K591: tool specs with known-answer checks a candidate tool cannot rewrite. The answers live in the spec, never in the
tool's own files, so a tool that edits its answers still fails.

python3 -m unittest worker.test_worker  (stdlib only)
"""
import copy


def spec_card(gap):
    """The checkable card of a tool gap: name, purpose, inputs and the known answers the tool must reproduce."""
    return {
        "name": str(gap.get("name", "")),
        "purpose": str(gap.get("purpose", "")),
        "inputs": [str(x) for x in (gap.get("inputs") or [])],
        "known_answers": [{"input": a.get("input"), "output": a.get("output")} for a in (gap.get("known_answers") or [])
                          if isinstance(a, dict)],
    }


def check_tool(tool_fn, spec):
    """Run tool_fn on each known answer's input and compare with the spec's expected output. Checks against the spec as
    given (copied first), so a tool that mutates spec["known_answers"] is still graded on the original list."""
    answers = copy.deepcopy(spec.get("known_answers") or [])
    if not answers:   # no known answers checks nothing: a pass here would let K592 file an unchecked gap
        return {"pass": False, "failures": [{"case": None, "reason": "spec has no known answers"}]}
    failures = []
    for k, a in enumerate(answers):
        try:
            got = tool_fn(a["input"])
        except Exception as x:
            failures.append({"case": k, "input": a["input"], "expected": a["output"], "got": f"{type(x).__name__}: {x}"})
            continue
        if got != a["output"]:
            failures.append({"case": k, "input": a["input"], "expected": a["output"], "got": got})
    return {"pass": not failures, "failures": failures}
