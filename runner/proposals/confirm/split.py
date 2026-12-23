"""Make a confirmation copy of a built task: train = 80% of train, dev = the held-out 20%, no test (queue P5b).
python3 -I split.py BUILT TASK OUT_BUILT SEED [TASKS_DIR [FRESH]]
FRESH (P5f): dev is that many new items from the task's generator with SEED, and train is the task's whole train split.
It writes OUT_BUILT/TASK-confirm/ and, under TASKS_DIR (a workspace copy, never committed), TASK-confirm/card.json: the
task's card with the new files' digests, since runner/run.py refuses data that does not match its card (first run, 2026-11-20)."""
import hashlib, json, os, random, shutil, struct, sys


def records(path):
    b, i, out = open(path, "rb").read(), 0, []
    while i < len(b):
        n = struct.unpack("<I", b[i:i + 4])[0]
        out.append(b[i:i + 4 + n]); i += 4 + n
    return out


def new_items(task, seed, n):
    """n (input, key) records from the task's own generator and settings (tasks/build.py), with another seed. Needs numpy."""
    if task != "anomaly":
        raise SystemExit(f"{task}: no generator here gives new items")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks"))
    import anomaly, build
    A = build.ANOMALY
    if seed == A["seed"]:
        raise SystemExit(f"seed {seed} is the task's own: these would be its train, dev and test items")
    X, y = anomaly.generate(seed, n, A["length"], A["rate"])
    rec = lambda b: struct.pack("<I", len(b)) + b
    return [rec(bytes(x)) for x in X], [rec(bytes([int(t)])) for t in y]


def main(built, task, out, seed, tasks_dir=None, fresh=0):
    name = task + "-confirm"
    src, dst = os.path.join(built, task), os.path.join(out, name)
    xs, ys = records(os.path.join(src, "train.in")), records(os.path.join(src, "train.key"))
    assert len(xs) == len(ys)
    dev_is = "confirmation split (20% of original train), queue P5b"
    if int(fresh):
        keep, conf = list(range(len(xs))), list(range(len(xs), len(xs) + int(fresh)))
        new = new_items(task, int(seed), int(fresh))
        xs, ys, dev_is = xs + new[0], ys + new[1], f"{fresh} new items from the task's generator, queue P5f"
    else:
        idx = list(range(len(xs)))
        random.Random(int(seed)).shuffle(idx)
        n_conf = len(idx) // 5
        conf, keep = sorted(idx[:n_conf]), sorted(idx[n_conf:])
    os.makedirs(dst, exist_ok=True)
    for split_name, part in (("train", keep), ("dev", conf)):
        open(os.path.join(dst, split_name + ".in"), "wb").write(b"".join(xs[i] for i in part))
        open(os.path.join(dst, split_name + ".key"), "wb").write(b"".join(ys[i] for i in part))
    json.dump({"task": task, "derived_from": "train", "seed": int(seed), "items": {"train": len(keep), "dev": len(conf)},
               "dev_is": dev_is}, open(os.path.join(dst, "manifest.json"), "w"), indent=1)
    if tasks_dir:
        card = json.load(open(os.path.join(tasks_dir, task, "card.json")))
        card["task"] = name
        card["data"] = {f: hashlib.sha256(open(os.path.join(dst, f), "rb").read()).hexdigest()
                        for f in ("train.in", "train.key", "dev.in", "dev.key")}
        card["items"] = {"train": len(keep), "dev": len(conf)}
        card["description"] = card.get("description", "") + (" | P5f confirmation copy: dev is new data" if int(fresh) else " | P5b confirmation copy: dev is a held-out 20% of train")
        card.pop("test_gate", None)
        os.makedirs(os.path.join(tasks_dir, name), exist_ok=True)
        json.dump(card, open(os.path.join(tasks_dir, name, "card.json"), "w"), indent=1)
    print(f"{name}: train {len(keep)}, confirmation {len(conf)}")


if __name__ == "__main__":
    main(*sys.argv[1:7])
