"""K550 grep arm: for each of the 10 questions, run `git grep -n -F -e <term>` at the commit pinned in QUESTIONS.md
and record the hits per question. Writes grep_hits.json. No answers are read. Standard library only.
Usage (repo root): python3 store/gnomon-trial/grep_arm.py"""
import json, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def parse(line):
    # git grep -n gives path:line:text; text may itself contain colons, so split at most twice.
    path, num, text = line.split(':', 2)
    return {"path": path, "line": int(num), "text": text}


def questions(path):
    # The pinned commit and each question's search terms (separated by ';') as written in QUESTIONS.md.
    text = open(path).read()
    m = re.search(r"commit[^0-9a-f]*([0-9a-f]{7,40})", text)
    qs = {}
    for q, terms in re.findall(r"^\W*(Q\d+)\b.*?terms:\s*(.+)$", text, re.M):
        qs[q] = [t.strip() for t in terms.split(";") if t.strip()]
    return (m.group(1) if m else ""), qs


def grep_at(commit, term):
    r = subprocess.run(["git", "grep", "-n", "-F", "-e", term, commit], capture_output=True, text=True, cwd=ROOT)
    pre = commit + ":"  # with a tree-ish, git prefixes each line with the commit; drop it
    return [l[len(pre):] if l.startswith(pre) else l for l in r.stdout.splitlines() if l]


def hits(commit, qs, run=None):
    run = run or grep_at
    return {q: [parse(l) for t in terms for l in run(commit, t)] for q, terms in sorted(qs.items())}


def main():
    commit, qs = questions(os.path.join(HERE, "QUESTIONS.md"))
    res = hits(commit, qs)
    with open(os.path.join(HERE, "grep_hits.json"), "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
