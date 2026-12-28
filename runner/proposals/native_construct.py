"""Keyless, opt-in source proposal producer. See NATIVE_CONSTRUCTION_PLAN.md.

Construction parses source, never executes it. The frozen manifest can be executed
only through runner/run.py. This is not a new scoring or admission policy.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from runner import run as R  # noqa: E402
from runner.proposals import extract  # noqa: E402


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def contract(name):
    if not R.CAND_NAME_RE.fullmatch(name):
        raise ValueError("invalid task name")
    path = Path(R.TASKS) / name / "card.json"
    card = read_json(path)
    if card["task"] != name or card["floor"] not in card["baselines"]:
        raise ValueError("task or baseline identity mismatch")
    if len(set(card["baselines"])) != len(card["baselines"]):
        raise ValueError("duplicate baseline")
    checker = (Path(R.HERE) / "checkers" / "label.py" if card["checker"] == "label"
               else path.parent / card["checker"])
    t = dict(name=name, card=card, card_path=str(path), checker=str(checker))
    return t, R.digests(t, [])


def source(path, card):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("symlink candidate directory")
    c = R.cand(str(path.resolve()))
    if c["lane"] != "pure":
        raise ValueError("this producer supports the pure lane only")
    R.is_feedback(c, card)
    code = {f: (path / f).read_bytes() for f in c["files"]}
    # Reuse the existing proposal source-size limits, not a new resource policy.
    for f, kind in (("train.py", "python"), ("infer.c", "c")):
        if len(code[f]) > extract.LIMITS[kind] or b"\0" in code[f]:
            raise ValueError("source outside proposal text bounds")
        code[f].decode("utf-8")
    return code


def hashes(code):
    return {f: digest(b) for f, b in code.items()}


def literals(node):
    # Only module-level initial values and call arguments, not indices,
    # function bodies, call receivers, imports, or protocol field accesses.
    if isinstance(node, ast.Constant):
        v = node.value
        if type(v) is int and v >= 2:
            yield node, v // 2
        elif type(v) is float and math.isfinite(v) and v > 0 and v / 2 > 0:
            yield node, v / 2
    elif isinstance(node, (ast.List, ast.Tuple)):
        for item in node.elts:
            yield from literals(item)
    elif isinstance(node, ast.Call):
        for item in node.args:
            yield from literals(item)
        for kw in node.keywords:
            yield from literals(kw.value)


def mutations(code):
    """Produce exact byte edits at AST locations; never eval, import or run code."""
    raw = code["train.py"]
    tree = ast.parse(raw)
    lines = raw.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for stmt in tree.body:
        if not isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)):
            continue
        for node, value in literals(stmt.value):
            start = offsets[node.lineno - 1] + node.col_offset
            end = offsets[node.end_lineno - 1] + node.end_col_offset
            before = raw[start:end]
            after = repr(value).encode("ascii")
            if before == after:
                continue
            changed = raw[:start] + after + raw[end:]
            if len(changed) > extract.LIMITS["python"]:
                continue
            ast.parse(changed)
            yield dict(code, **{"train.py": changed}), dict(
                file="train.py", start=start, end=end, before=before.decode(),
                after=after.decode())


def compatible(record, t, native):
    """Caller-provided record compatibility, not authenticity, generalization or a ranking."""
    card, name = t["card"], t["name"]
    if (record["task"], record["split"], record["n"], record["metric"]) != (
            name, "dev", card["items"]["dev"], card["metric"]):
        return False
    if record["floor"]["baseline"] != card["floor"]:
        return False
    if not isinstance(record["candidates"], dict):
        return False
    # Fail closed on conflicting or duplicate digest names. Do not use test
    # results or historical accuracy/cost as selection objectives.
    ds = {x["name"]: x["sha256"] for x in record["digests"]}
    if len(ds) != len(record["digests"]):
        return False
    required = {R.rel(t["card_path"]), R.rel(t["checker"])}
    required = required | {f"built/{name}/{p}" for p in (
        "train.in", "train.key", "dev.in", "dev.key")}
    return required <= {x["name"] for x in native if ds.get(x["name"]) == x["sha256"]}


def references(evidence, t, native, roots, baselines):
    """Yield compatible artifacts in a stable, non-score-ranked order."""
    choices, refused = [], []
    for path in sorted(set(map(str, evidence))):
        try:
            payload = Path(path).read_bytes()
            record = json.loads(payload)
            if not compatible(record, t, native):
                raise ValueError("task/split/card/checker/data identity mismatch")
            for name, row in record["candidates"].items():
                if not R.CAND_NAME_RE.fullmatch(name) or not isinstance(row, dict):
                    continue
                if (row.get("lane", "pure") != "pure" or row.get("invalid", False) is not False
                        or (name.startswith("online-") and row.get("invalid") is not False)
                        or row.get("counter_exit") != [0, 0]
                        or any(type(x) is not int for x in row["counter_exit"])
                        or not isinstance(row.get("items"), list) or len(row["items"]) != record["n"]
                        or any(not isinstance(x, dict) or type(x.get("score")) not in (int, float)
                               or not 0 <= x["score"] <= 1 for x in row["items"])):
                    continue
                for root in roots:
                    try:
                        code = source(Path(root) / name, t["card"])
                        if hashes(code) != row["code"]:
                            continue
                        if name in baselines and code != baselines[name]:
                            continue
                        choices.append((name in baselines, name, path, str(root), code,
                                        digest(payload)))
                    except (OSError, ValueError, UnicodeError, R.Failed, KeyError):
                        continue
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            refused.append(dict(path=path, reason=str(exc)))
    return sorted(choices, key=lambda x: x[:4]), refused


def freeze(task, evidence, output, variants, roots=(), rounds=5):
    """Internal native primitive: freeze one lineage and its unscored variants."""
    if type(variants) is not int or variants <= 0 or type(rounds) is not int or rounds <= 0:
        raise ValueError("positive caller-supplied work budget required")
    t, native = contract(task)
    card = t["card"]
    baselines = {name: source(Path(R.CANDS) / name, card) for name in card["baselines"]}
    choices, refused = references(evidence, t, native, (R.CANDS, *roots), baselines)
    manifest = dict(version=1, producer_sha256=R.sha_file(__file__), task=task,
                    split="dev", native=native, rounds=rounds,
                    budget=variants, baselines=card["baselines"], floor=card["floor"],
                    checker=card["checker"], output_bound=card["output"]["max_len"],
                    feedback=card.get("feedback", False), refused=refused,
                    parent=None, candidates={}, mutations=[], status="abstain")
    artifacts = dict(baselines)
    for _, name, path, root, code, evidence_sha in choices:
        try:
            edits = mutations(code)
            for changed, edit in edits:
                # Content-based name and unchanged feedback semantics.
                prefix = "online-" if name.startswith("online-") else ""
                child = prefix + "native-" + hashes(changed)["train.py"][:24]
                if child in artifacts or child == name:
                    continue
                artifacts[child] = changed
                manifest["mutations"].append(dict(candidate=child, **edit))
                if len(manifest["mutations"]) == variants:
                    break
        except (SyntaxError, ValueError, UnicodeError, RecursionError):
            # A failed parse is not a candidate and must not leave half a lineage.
            artifacts = dict(baselines)
            manifest["mutations"] = []
            continue
        if manifest["mutations"]:
            artifacts[name] = code
            manifest["parent"] = dict(name=name, evidence=path, evidence_sha256=evidence_sha,
                                      source_root=root, code=hashes(code))
            manifest["status"] = "frozen"
            break
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    if manifest["status"] == "frozen":
        for name, code in artifacts.items():
            dst = out / "candidates" / name
            dst.mkdir(parents=True)
            for f, raw in code.items():
                (dst / f).write_bytes(raw)
            manifest["candidates"][name] = hashes(code)
    else:
        manifest["reason"] = "no compatible source with an applicable mutation"
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest, R.sha_file(str(path))


def execute(output, expected_sha, data):
    """Revalidate the frozen manifest and run strictly through the guarded runner."""
    out = Path(output).resolve()
    path = out / "manifest.json"
    raw = path.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError("manifest identity mismatch")
    m = json.loads(raw)
    if m["version"] != 1 or m["split"] != "dev" or m["status"] != "frozen":
        raise ValueError("no frozen dev plan")
    if m["producer_sha256"] != R.sha_file(__file__):
        raise ValueError("construction producer changed")
    names = m["baselines"] + [m["parent"]["name"]] + [x["candidate"] for x in m["mutations"]]
    names = list(dict.fromkeys(names))
    if set(names) != set(m["candidates"]) or not m["mutations"]:
        raise ValueError("frozen candidate set mismatch")

    def validate():
        if digest(path.read_bytes()) != expected_sha:
            raise ValueError("manifest identity mismatch")
        t, native = contract(m["task"])
        card = t["card"]
        if native != m["native"] or card["baselines"] != m["baselines"] or card["floor"] != m["floor"]:
            raise ValueError("task/native contract changed")
        paths = []
        for name in names:
            if not R.CAND_NAME_RE.fullmatch(name):
                raise ValueError("invalid frozen candidate name")
            p = out / "candidates" / name
            if hashes(source(p, card)) != m["candidates"][name]:
                raise ValueError("frozen candidate changed: " + name)
            paths.append(str(p))
        return t, paths

    def read_output(p):
        if p.is_symlink() or not p.is_file():
            raise ValueError("missing/nonregular runner output")
        raw = p.read_bytes()
        return json.loads(raw), digest(raw)

    # Caller supplies the separately retained SHA. This is not a signature,
    # and rechecks are not protection from a concurrent hostile workspace.
    t, paths = validate()
    rep, dev, status = out / "reproduce.json", out / "evaluation.json", out / "execution.json"
    if any(p.exists() or p.is_symlink() for p in (rep, dev, status)):
        raise ValueError("run outputs already exist")
    common = ["--data", str(Path(data).resolve()), "--task", m["task"], "--cand", *paths]
    runner = [sys.executable, "-I", str(Path(R.HERE) / "run.py")]
    subprocess.run([*runner, "reproduce", *common, "--out", str(rep)], check=True)
    r, rep_sha = read_output(rep)
    weights = {}
    if not isinstance(r, list):
        raise ValueError("malformed reproduction output")
    for row in r:
        name = row["candidate"]
        hs = row["sha256"]
        if (name in weights or row["task"] != m["task"] or row["lane"] != "pure"
                or row["identical"] is not True or not isinstance(hs, list) or len(hs) != 2
                or hs[0] != hs[1] or not isinstance(hs[0], str) or len(hs[0]) != 64
                or any(c not in "0123456789abcdef" for c in hs[0])):
            raise ValueError("reproduction output does not match frozen plan")
        weights[name] = hs[0]
    if set(weights) != set(names):
        raise ValueError("reproduction candidate set mismatch")
    t, paths = validate()
    if dev.exists() or dev.is_symlink():
        raise ValueError("evaluation output already exists")
    subprocess.run([*runner, "evaluate", *common, "--split", "dev", "--rounds",
                    str(m["rounds"]), "--out", str(dev)], check=True)
    t, paths = validate()
    d, dev_sha = read_output(dev)
    if (d["task"] != m["task"] or d["split"] != "dev" or d["n"] != t["card"]["items"]["dev"]
            or d["metric"] != t["card"]["metric"] or d["floor"]["baseline"] != m["floor"]
            or d["rounds"] != m["rounds"] or set(d["candidates"]) != set(names)
            or d["digests"] != R.digests(t, [R.cand(p) for p in paths])
            or R.sha_file(str(rep)) != rep_sha):
        raise ValueError("evaluation output does not match frozen plan")
    for name, row in d["candidates"].items():
        if row["code"] != m["candidates"][name] or row["weights_sha256"] != weights[name]:
            raise ValueError("evaluation artifact differs from reproduced candidate")
    with status.open("x", encoding="utf-8") as f:
        json.dump(dict(status="outputs_matched", manifest_sha256=expected_sha,
                       reproduction_sha256=rep_sha, evaluation_sha256=dev_sha), f, sort_keys=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    plan = subs.add_parser("freeze")
    plan.add_argument("--task", required=True)
    plan.add_argument("--evidence", nargs="+", required=True)
    plan.add_argument("--source-root", action="append", default=[])
    plan.add_argument("--out", required=True)
    plan.add_argument("--variants", type=int, required=True)
    plan.add_argument("--rounds", type=int, default=5)  # native runner default
    run = subs.add_parser("run")
    run.add_argument("--out", required=True)
    run.add_argument("--manifest-sha", required=True)
    run.add_argument("--data", required=True)
    args = p.parse_args()
    try:
        if args.cmd == "freeze":
            m, sha = freeze(args.task, args.evidence, args.out, args.variants,
                            args.source_root, args.rounds)
            print(json.dumps(dict(status=m["status"], manifest_sha256=sha,
                                  variants=len(m["mutations"]))))
        else:
            execute(args.out, args.manifest_sha, args.data)
    except (ValueError, OSError, KeyError, R.Failed, subprocess.CalledProcessError) as exc:
        p.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
