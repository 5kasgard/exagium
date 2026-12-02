"""P5c check added after the run: does window overlap inflate the text result? (not part of the fixed rules)

python3 -I overlap.py TINYSHAKESPEARE.txt CARD.json CONFIRM.json

Text items are 16-byte windows cut at random positions of one text (transfer/tasks.py). split.py's random 80/20 cut
leaves some held-out targets inside a kept item's window, and a model that counts n-grams inside its inputs has then
seen that target with its context. This rebuilds the positions (checked against the card's digests), marks every
confirmation item whose target lies inside a kept window, and repeats rule 1 on the unmarked items only."""
import hashlib, json, random, struct, sys

import numpy as np

CTX, N_TRAIN, N_KEEP, SEED = 16, 30000, 24000, 20261202
FAMILIES = ("label-gbdt", "label-mlp16", "label-linear")


def main(text, card_path, conf_path):
    raw = np.frombuffer(open(text, "rb").read(), dtype=np.uint8)
    cut = len(raw) * 9 // 10
    vocab = np.unique(raw[:cut])
    cls = np.full(256, 255, dtype=np.int64)
    cls[vocab] = np.arange(len(vocab))
    pos = np.sort(np.random.default_rng(1).choice(np.arange(CTX, cut), size=N_TRAIN, replace=False))[:N_KEEP]
    rec = lambda bs: b"".join(struct.pack("<I", len(b)) + b for b in bs)
    card = json.load(open(card_path))["data"]
    assert hashlib.sha256(rec([raw[p - CTX:p].tobytes() for p in pos])).hexdigest() == card["train.in"], "train.in"
    assert hashlib.sha256(rec([bytes([cls[raw[p]]]) for p in pos])).hexdigest() == card["train.key"], "train.key"
    idx = list(range(N_KEEP))
    random.Random(SEED).shuffle(idx)
    n = N_KEEP // 5
    conf, kept = pos[sorted(idx[:n])], pos[sorted(idx[n:])]
    j = np.searchsorted(kept, conf, side="right")
    seen = np.array([k < len(kept) and kept[k] <= p + CTX for k, p in zip(j, conf)])
    cands = json.load(open(conf_path))["candidates"]
    sc = {k: np.array([i["score"] for i in v["items"]], dtype=float) for k, v in cands.items()}
    out = {"items": int(n), "target_inside_a_kept_window": int(seen.sum()), "candidates": {}}
    for name in sorted(sc):
        s = sc[name]
        row = {"all": s.mean(), "seen": s[seen].mean(), "unseen": s[~seen].mean()}
        if name.startswith("prop-"):
            diffs = {f: (s - sc[f])[~seen] for f in FAMILIES}
            row["unseen_vs"] = {f: [d.mean(), d.std(ddof=1) / np.sqrt(len(d))] for f, d in diffs.items()}
            row["rule1_unseen"] = all(m > 2 * se for m, se in row["unseen_vs"].values())
        out["candidates"][name] = row
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:4])
