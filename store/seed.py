"""Write store/seeds.json from outside taxonomies (queue P11; claude/forge-library-2026-12-02.md).

    python3 -I store/seed.py [OUT]

Seeds are problem kinds named by sources outside the Forge, copied by script (no model writes them). A seed is
not a claim that the Forge can do the task; its status stays "seeded" until a task card and a scored run exist.
The lists are starting points, not complete: new kinds also arrive from research cards, results and outside agents.
"""
import datetime
import hashlib
import json
import sys
import urllib.request

SOURCES = {
    # every model pipeline tag on the Hub (52 on 2026-12-02); /api/tasks lists 47 of them with task pages
    "huggingface": "https://huggingface.co/api/models-tags-by-type",
    "openml": "https://www.openml.org/api/v1/json/tasktype/list",
}


def fetch(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read()


def parse_huggingface(raw):
    return [{"id": "hf:" + t["id"], "name": t["label"] if "label" in t else t["id"]}
            for t in json.loads(raw)["pipeline_tag"]]


def parse_openml(raw):
    return [{"id": "openml:" + t["id"], "name": t["name"]}
            for t in json.loads(raw)["task_types"]["task_type"]]


PARSE = {"huggingface": parse_huggingface, "openml": parse_openml}


def build(get=fetch, today=None):
    today = today or datetime.date.today().isoformat()
    out = {"fetched": today, "sources": {}, "problems": []}
    for name, url in SOURCES.items():
        raw = get(url)
        out["sources"][name] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest()}
        for s in PARSE[name](raw):
            out["problems"].append(dict(s, source=url))
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "store/seeds.json"
    with open(path, "w") as f:
        json.dump(build(), f, indent=1)
        f.write("\n")
