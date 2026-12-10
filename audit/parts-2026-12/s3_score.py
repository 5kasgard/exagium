"""Score S3: map picks to modules, keep pairs both model families chose, check controls. python3 -I s3_score.py S2 RUNS_DIR"""
import json, os, re, sys, glob, collections
s2 = json.load(open(sys.argv[1]))
for k, m in {"P26c": "rabbithole:rabbithole/calibration.py", "P26a": "rabbithole:rabbithole/tether.py"}.items():
    if m not in s2[k][:20]:
        s2[k] = s2[k][:19] + [m]
picks = collections.defaultdict(lambda: collections.defaultdict(dict))   # item -> module -> {engine: why}
fails = []
for d in sorted(glob.glob(sys.argv[2] + "/*")):
    for f in glob.glob(d + "/reply-*.json"):
        r = json.load(open(f)); t = r.get("text") or ""
        m = re.search(r"\{.*\}", t, re.S)
        try:
            j = json.loads(m.group(0))
        except Exception:
            fails.append((os.path.basename(d), r.get("engine"), r.get("status"))); continue
        for iid, lst in j.items():
            for p in lst or []:
                try:
                    mod = s2[iid][int(p["m"]) - 1]
                except (KeyError, IndexError, ValueError, TypeError):
                    continue
                picks[iid][mod][r.get("engine")] = p.get("why", "")
both = {i: {m: w for m, w in ms.items() if len(w) >= 2} for i, ms in picks.items()}
both = {i: ms for i, ms in both.items() if ms}
ctl = {"P26a": ["rabbithole:rabbithole/tether.py"], "P26c": ["rabbithole:rabbithole/calibration.py", "rabbithole:rabbithole/routing.py"],
       "P26e": ["rabbithole:rabbithole/experiment.py"], "P26g": ["rabbithole:rabbithole/provenance.py"]}
for k, w in ctl.items():
    print("control", k, "either:", any(x in picks.get(k, {}) for x in w), "both:", any(x in both.get(k, {}) for x in w))
print("failed replies:", fails)
print("items with any pick:", len(picks), "| pairs picked by both families:", sum(len(v) for v in both.values()))
json.dump(both, open("s3_both.json", "w"), indent=1)
by_repo = collections.Counter(m.split(":")[0] for ms in both.values() for m in ms)
print("agreed pairs by repo:", dict(by_repo))
