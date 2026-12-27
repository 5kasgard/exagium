"""K550: grep arm. For each of the 10 questions, run `git grep -n -F -e <term>` for its search terms at the commit pinned in QUESTIONS.md, and record the hits. Standard library only. Writes grep_hits.json; does not read answers.json."""
import json, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def parse(line):
    """One `git grep -n` line 'path:line:text' -> (path, line number, text). Text may contain colons."""
    path, num, text = line.split(':', 2)
    return path, int(num), text


def read_questions(text):
    """(pinned commit, {Qn: [terms]}) from QUESTIONS.md. Assumed format: 'commit <sha>' and 'Qn ... terms: `a` `b`'."""
    m = re.search(r"commit[^0-9a-f]*([0-9a-f]{7,40})", text)
    commit = m.group(1) if m else ""
    terms = {}
    for n in range(1, 11):
        m = re.search(rf"^\W*Q{n}\b.*?terms?:(.*)$", text, re.M | re.I)
        terms[f"Q{n}"] = re.findall(r"`([^`]+)`", m.group(1)) if m else []
    return commit, terms


def hits(commit, terms):
    """{Qn: [hit, ...]} with a list for every question, even when empty. git grep prints 'commit:path:line:text' when given a commit."""
    out = {}
    for q, ts in terms.items():
        rows = []
        for t in ts:
            r = subprocess.run(["git", "grep", "-n", "-F", "-e", t, commit, "--"],
                               capture_output=True, text=True, cwd=ROOT)
            for line in r.stdout.splitlines():
                if line.startswith(commit + ":"):
                    line = line[len(commit) + 1:]
                path, num, txt = parse(line)
                rows.append({"term": t, "path": path, "line": num, "text": txt})
        out[q] = rows
    return out


def main():
    with open(os.path.join(HERE, "QUESTIONS.md")) as f:
        commit, terms = read_questions(f.read())
    with open(os.path.join(HERE, "grep_hits.json"), "w") as f:
        json.dump({"commit": commit, "hits": hits(commit, terms)}, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
