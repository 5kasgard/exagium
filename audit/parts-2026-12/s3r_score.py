"""Score the reverse sweep. python3 -I s3r_score.py INDEX RUNS_DIR"""
import json, re, sys, glob, os, collections
idx = {(p, k): m for p, k, m in json.load(open(sys.argv[1]))}
picks = collections.defaultdict(lambda: collections.defaultdict(dict))   # module -> item -> {engine: why}
fails, seen = [], set()
for d in glob.glob(sys.argv[2] + "/*"):
    src = open(d + "/source.txt").read() if os.path.exists(d + "/source.txt") else ""
    m = re.search(r"p26-r-(\d+)\.md", src)
    if not m:
        continue
    p = int(m.group(1)); seen.add(p)
    for f in glob.glob(d + "/reply-*.json"):
        r = json.load(open(f)); t = r.get("text") or ""
        j = re.search(r"\{.*\}", t, re.S)
        try:
            j = json.loads(j.group(0))
        except Exception:
            fails.append((p, r.get("engine"), r.get("status"), str(r.get("error"))[:80])); continue
        for k, lst in j.items():
            mod = idx.get((p, int(k))) if str(k).isdigit() else None
            if not mod: continue
            for x in lst or []:
                if isinstance(x, dict) and x.get("item"):
                    picks[mod][x["item"]][{"openrouter": "nemotron", "nvidia": "nemotron", "groq": "gptoss", "cloudflare": "gptoss"}.get(r.get("engine"), r.get("engine"))] = x.get("why", "")
both = {m: {i: w for i, w in its.items() if len(w) >= 2} for m, its in picks.items()}
both = {m: v for m, v in both.items() if v}
print("prompts answered:", len(seen), "of 21 | failed replies:", len(fails), fails[:4])
ctl = {"rabbithole:rabbithole/tether.py": "P26a", "rabbithole:rabbithole/calibration.py": "P26c",
       "rabbithole:rabbithole/experiment.py": "P26e", "rabbithole:rabbithole/provenance.py": "P26g"}
for m, i in ctl.items():
    print("control", m.split("/")[-1], "->", i, "either:", i in picks.get(m, {}), "both:", i in both.get(m, {}))
print("modules with an agreed item:", len(both), "| agreed pairs:", sum(len(v) for v in both.values()))
json.dump(both, open("s3r_both.json", "w"), indent=1)
