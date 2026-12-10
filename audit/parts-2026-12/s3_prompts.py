"""S3 prompts: each open Forge item with its top-20 BM25 cards; controls injected. python3 -I s3_prompts.py QUEUE CARDS S2 OUTDIR PER"""
import json, os, sys
q = json.load(open(sys.argv[1])); cards = {f"{c['repo']}:{c['path']}": c for c in map(json.loads, open(sys.argv[2]))}
s2 = json.load(open(sys.argv[3])); out, per = sys.argv[4], int(sys.argv[5])
by = {i["id"]: i for i in q["items"]}
ctl = {"P26c": "rabbithole:rabbithole/calibration.py", "P26a": "rabbithole:rabbithole/tether.py"}   # known matches not in top 5
for k, m in ctl.items():
    if m not in s2[k][:20]:
        s2[k] = s2[k][:19] + [m]
HEAD = """You are judging whether modules from other code repositories could help items in a software project's work queue (The Forge: agents build, test and verify ML systems against hardware measurements; it keeps a work queue, a findings register, free-model workers and a reviewer tier).
For each ITEM below, read its candidate MODULES (repo:path, its docstring, its top-level names). Pick only modules that would concretely help do that item (code to port or adapt, a tested method to reuse), not ones that merely share words. Most items will have none.
Reply with JSON only: {"ITEM_ID": [{"m": <candidate number>, "why": "<= 20 words"}], ...}; use [] for none. Include every item id.
"""
os.makedirs(out, exist_ok=True)
ids = sorted(s2)
for n in range(0, len(ids), per):
    parts = [HEAD]
    for iid in ids[n:n + per]:
        i = by[iid]
        parts.append(f"\nITEM {iid}: {i['title']}\n  next: {' '.join(i.get('next', '').split())[:350]}\n  MODULES:")
        for k, m in enumerate(s2[iid][:20], 1):
            c = cards[m]
            parts.append(f"   {k}. {m} | {c['doc'][:160]} | {', '.join(c['defs'][:6])}")
    open(f"{out}/p26-s3-{n // per:02d}.md", "w").write("\n".join(parts) + "\n")
print(len(ids), "items;", len(os.listdir(out)), "prompts; max bytes", max(os.path.getsize(f"{out}/{f}") for f in os.listdir(out)))
