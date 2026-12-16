"""Q86 step 3: count whether the splitter produced the pieces of the 54 resplit items."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "worker"))
import queue_ops as Q  # noqa: E402


PLAN = "Measure whether each of the 54 items parked with outcome 'resplit' has either split_tried or sub-items (pieces). Holds when all explained; fails when any have neither; invalid if queue unreadable or count != 54."


def _queue_path():
    return os.environ.get("QUEUE_JSON", os.path.join(os.path.dirname(HERE), "worker", "queue.json"))


def run():
    path = _queue_path()
    try:
        with open(path) as f:
            q = json.load(f)
    except Exception as e:
        return {"error": f"queue read failed: {e}"}

    items = q.get("items", [])
    resplit_items = [i for i in items if any(r.get("to") == "parked" and r.get("outcome") == "resplit" for r in reversed(i.get("runs") or []))]
    children = {}
    for i in items:
        p = i.get("split_from")
        if p:
            children.setdefault(p, []).append(i["id"])

    resplit_total = len(resplit_items)
    with_split_tried = sum(1 for i in resplit_items if i.get("split_tried"))
    with_pieces = sum(1 for i in resplit_items if i["id"] in children)
    split_tried_no_pieces = [i["id"] for i in resplit_items if i.get("split_tried") and i["id"] not in children]

    return {"resplit_total": resplit_total, "with_split_tried": with_split_tried, "with_pieces": with_pieces, "split_tried_no_pieces": split_tried_no_pieces}


def rule(r):
    if "error" in r:
        return {"verdict": "invalid", "why": r["error"]}
    if r.get("resplit_total") != 54:
        return {"verdict": "invalid", "why": f"resplit_total is {r.get('resplit_total')}, expected 54"}
    neither = r["resplit_total"] - r["with_pieces"] - len(r["split_tried_no_pieces"])
    return {"verdict": "holds", "why": "all 54 resplit items have either pieces or split_tried"} if neither == 0 else {"verdict": "fails", "why": f"{neither} resplit items have neither pieces nor split_tried"}


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
