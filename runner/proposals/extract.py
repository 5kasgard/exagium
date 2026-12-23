"""Take a proposal's files out of a model reply (queue P5). Runs with no secrets; the reply is untrusted text.
python3 -I extract.py REPLY.md CAND_DIR   -> writes CAND_DIR/{train.py, infer.c, README.md}; exit 1 with a reason if
the reply does not hold exactly what is asked: a ```hypothesis block, one ```python block for train.py and one ```c
block for infer.c (the first of each kind is taken), each within its size limit. Nothing in the reply is executed here.
If fixes.json lies beside REPLY.md (known_fix.py, 2026-12-22), its edits are applied to train.py: the program that was scored
is the repaired one, and whoever confirms or admits it must get the same. An edit that does not replay on exactly the text it
was made on (sha256 before and after) fails the extraction."""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I leaves the script folder off sys.path
import known_fix  # noqa: E402

LIMITS = {"hypothesis": 3000, "python": 40000, "c": 40000}
FENCE = re.compile(r"^```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)^```[ \t]*$", re.S | re.M)
KINDS = {"hypothesis": "hypothesis", "text": "hypothesis", "python": "python", "py": "python", "c": "c"}


def blocks(reply):
    out = {}
    for lang, body in FENCE.findall(reply):
        kind = KINDS.get(lang.lower())
        if kind and kind not in out:
            out[kind] = body
    return out


def extract(reply, dst, fixes=()):
    b = blocks(reply)
    missing = [k for k in LIMITS if k not in b]
    if missing:
        return f"missing block(s): {', '.join(missing)}"
    for k, lim in LIMITS.items():
        if len(b[k].encode()) > lim:
            return f"{k} block is {len(b[k].encode())} bytes, over {lim}"
        if "\x00" in b[k]:
            return f"{k} block holds a NUL byte"
    if "def " not in b["python"] or "main" not in b["c"]:
        return "train.py has no function or infer.c has no main"
    train = known_fix.apply(b["python"], fixes)
    if train is None:
        return "fixes.json does not fit this reply"
    os.makedirs(dst, exist_ok=True)
    for f, text in (("train.py", train), ("infer.c", b["c"]),
                    ("README.md", "# Proposal (model-written, untrusted)\n\n" + b["hypothesis"].strip() + "\n")):
        with open(os.path.join(dst, f), "w") as fh:
            fh.write(text)
    return None


if __name__ == "__main__":
    fx = os.path.join(os.path.dirname(sys.argv[1]), "fixes.json")
    try:
        fixes = json.load(open(fx)) if os.path.exists(fx) else ()
    except (OSError, ValueError):
        fixes = None   # unreadable edits fit no reply: refused below, never a crash or the reply without them
    reply = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    why = extract(reply, sys.argv[2], fixes) if fixes is not None else "fixes.json does not fit this reply"
    fin = os.path.join(os.path.dirname(sys.argv[1]), "finish")
    if why and os.path.exists(fin) and open(fin).read().strip() == "length":
        why = "cut off by the model's output limit; " + why   # a model limit, recorded as such (P20a)
    if why:
        print(f"not extracted: {why}")
        sys.exit(1)
    print("extracted")
