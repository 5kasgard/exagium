"""Reverse sweep: every eligible public module judged against all open Forge items. python3 -I s3r_prompts.py QUEUE CARDS OUTDIR PER"""
import json, os, re, sys
PUBLIC = ("rabbithole", "gnomon", "polymechania", "mycel")   # never a private repo (incident 2026-12-11)
q = json.load(open(sys.argv[1])); out, per = sys.argv[3], int(sys.argv[4])
def eligible(c):
    if c["repo"] not in PUBLIC or c["is_test"]: return False
    p = c["path"]
    return not (c["repo"] == "polymechania" and (p.startswith("bench/archive/") or re.search(r"(^|/)solutions[^/]*/", p)))
mods = [c for c in map(json.loads, open(sys.argv[2])) if eligible(c)]
live = [i for i in q["items"] if i["status"] not in ("done", "parked")]
items = "\n".join(f"{i['id']}: {' '.join(i['title'].split())[:110]}" for i in sorted(live, key=lambda i: i["id"]))
HEAD = f"""You are matching modules from other code repositories to items in a software project's work queue (The Forge: agents build, test and verify ML systems against hardware measurements; it keeps a work queue, a findings register, free-model workers and a reviewer tier).
OPEN ITEMS (id: title):
{items}

For each MODULE below, name the open items it would concretely help (code to port or adapt, a tested method to reuse); not items that merely share words. Most modules help none.
Reply with JSON only: {{"<module number>": [{{"item": "<ITEM_ID>", "why": "<= 20 words"}}], ...}}; use [] for none; include every module number.
"""
os.makedirs(out, exist_ok=True)
index = []
for n in range(0, len(mods), per):
    parts = [HEAD, "MODULES:"]
    for k, c in enumerate(mods[n:n + per], 1):
        parts.append(f"{k}. {c['repo']}:{c['path']} ({c['lines']} lines) | {c['doc'][:260]} | {', '.join(c['defs'][:8])}")
        index.append([n // per, k, f"{c['repo']}:{c['path']}"])
    open(f"{out}/p26-r-{n // per:02d}.md", "w").write("\n".join(parts) + "\n")
json.dump(index, open(f"{out}/index.json", "w"))
print(len(mods), "modules;", len(live), "items;", len(os.listdir(out)) - 1, "prompts; max bytes",
      max(os.path.getsize(f"{out}/{f}") for f in os.listdir(out) if f.endswith(".md")))
