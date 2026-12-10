"""S2: BM25 candidates from each open Forge item to the repo cards. python3 -I s2.py EXAGIUM QUEUE_JSON CARDS OUT"""
import json, re, sys
sys.path.insert(0, sys.argv[1] + "/worker")
import repo_index as RI
q = json.load(open(sys.argv[2]))
cards = [json.loads(l) for l in open(sys.argv[3])]
mods = [{"path": f"{c['repo']}:{c['path']}", "doc": c["doc"], "parts": [{"sig": d, "doc": ""} for d in c["defs"]]}
        for c in cards if not c["is_test"] and not c["path"].startswith("bench/")]
RH = {re.sub(r"\.py$", "", c["path"].split("/")[-1]) for c in cards if c["repo"] == "rabbithole"}
def scrub(t):   # remove file paths and RabbitHole module names, so a control cannot match on a name
    t = re.sub(r"\S*[/\\]\S*|\S+\.(py|md|js|ts|rs)\b", " ", t)
    return " ".join(w for w in t.split() if re.sub(r"\W", "", w).lower() not in RH)
live = [i for i in q["items"] if i["status"] not in ("done", "parked")]
out = {}
for i in live:
    text = scrub(i["title"] + " " + i.get("next", "")[:1500])
    out[i["id"]] = [m["path"] for m in RI.rank_bm25(mods, text, 20)]
json.dump(out, open(sys.argv[4], "w"))
ctl = {"P26a": ["rabbithole:rabbithole/tether.py"], "P26c": ["rabbithole:rabbithole/calibration.py", "rabbithole:rabbithole/routing.py"],
       "P26e": ["rabbithole:rabbithole/experiment.py"], "P26g": ["rabbithole:rabbithole/provenance.py"]}
hits = 0
for k, want in ctl.items():
    got = out.get(k, [])
    pos = min([got.index(w) + 1 for w in want if w in got] or [None], key=lambda x: x or 99)
    hits += bool(pos and pos <= 5)
    print(k, "rank", pos, "top3", got[:3])
print("controls in top 5:", hits, "of 4 ->", "TRUSTED (S3 judges top 5)" if hits >= 3 else "NOT trusted (S3 judges top 20)")
print("open items ranked:", len(out), "| candidate modules:", len(mods))
