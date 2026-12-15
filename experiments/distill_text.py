"""Pre-registered P19 experiment: zero-token lossless backoff-pruned C distillation of label-kn on text."""
import hashlib, importlib.util, json, os, shutil, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"
DATA_PINS = {
    "train.in": "af59c98be20ead17f0c9599b205502d2f0b393cb34b3ea4425088215a252e5a2",
    "train.key": "6aeff15e116890238794dab4e569e9dd9cd7c5248b89066cbed861734a759899",
    "dev.in": "5058739a7205780dd376cb33c62fc5dfa2a25ad84da3bd1422af1a6c118b5727",
    "dev.key": "2f3c19450a8ee54220689c3c8b4d29a7d7a70e6ed72d20a898cf072d22dd2eaf",
}

PLAN = (
    "Question (queue P19, zero LLM tokens, zero dev/test leakage): Can exact bottom-up DP + lossless backoff "
    "pruning + pre-built uint64 hash table / 1-2-gram LUTs (MAGIC_KNL1 in distill/text.py and "
    "runner/candidates/label-kn-lut/) replicate runner/candidates/label-kn on text dev (n=6,000) with 100% "
    "agreement (6,000/6,000) at <=0.05x its instructions/item (>=20x speedup) and <=0.25x weights bytes? "
    "Protocol: train label-kn on text train (n=24,000) -> teacher.weights.bin; distill exact_kn_lut via "
    "distill/text.py; train formal candidate runner/candidates/label-kn-lut/train.py twice to verify byte-for-byte "
    "reproducibility and exact identity with distill/text.py; select student_kn_pruned strictly on train's last-20% "
    "tuning split from (max_len, min_ctx_count) grid and refit on 100% train. Meter teacher (label-kn), "
    "exact_kn_lut (label-kn-lut/infer.c), and student_kn_pruned (distill/infer_kn_lut.c) on dev (n=6,000) via "
    "counter/count.py --reps 2. "
    "Decision rule fixed before run: invalid if DATA_PINS fail, dev_items != 6000, teacher dev_acc < 0.48, "
    "reproduce_identical is false, candidate_matches_distill is false, or any counter exact/stdout_identical/"
    "client_request_clean/F052/F053 check fails; holds iff exact_kn_lut achieves agreement == 1.0, dev_acc == "
    "teacher.dev_acc, ir_per_item <= 0.05 * teacher.ir_per_item, ir_per_item_with_startup <= 0.05 * "
    "teacher.ir_per_item_with_startup, and weights_bytes <= 0.25 * teacher.weights_bytes, AND student_kn_pruned "
    "achieves dev_acc >= teacher.dev_acc - 0.010, weights_bytes < exact_kn_lut.weights_bytes, and ir_per_item <= "
    "0.05 * teacher.ir_per_item; fails otherwise."
)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        import atexit
        d = tempfile.mkdtemp(prefix="distill-text-np-")
        atexit.register(shutil.rmtree, d, True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", d, "--break-system-packages", NUMPY], check=True)
        sys.path.insert(0, d)
        cur = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = f"{d}{os.pathsep}{cur}" if cur else d
        import numpy as np
        return np


def _ensure_valgrind():
    if shutil.which("valgrind"):
        return
    subprocess.run(["sudo", "apt-get", "-o", "Acquire::Retries=5", "update", "-qq"], check=True)
    subprocess.run(["sudo", "apt-get", "-o", "Acquire::Retries=5", "install", "-y", "-qq", "valgrind"], check=True)


def _records(path):
    with open(path, "rb") as fh:
        data = fh.read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def run():
    _ensure_numpy()
    _ensure_valgrind()
    sys.dont_write_bytecode = True
    DO = _load(os.path.join(ROOT, "distill", "optdigits.py"), "_distill_optdigits")
    DT = _load(os.path.join(ROOT, "distill", "text.py"), "_distill_text")
    CC = _load(os.path.join(ROOT, "compose", "cascade.py"), "_compose_cascade")
    KN = _load(os.path.join(ROOT, "runner", "candidates", "label-kn", "train.py"), "_label_kn_train")
    B = _load(os.path.join(ROOT, "tasks", "build.py"), "_tasks_build")

    card_path = os.path.join(ROOT, "tasks", "text", "card.json")
    with open(card_path, encoding="utf-8") as fh:
        card = json.load(fh)
    vocab_bytes = bytes(ord(ch) for ch in card["class_chars"])

    with tempfile.TemporaryDirectory(prefix="p19-text-work-") as wd:
        tasks_dir = os.path.join(wd, "tasks")
        cache_dir = os.path.join(wd, "cache")
        os.makedirs(tasks_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
        B.build_label(tasks_dir, cache_dir, ["text"])
        tdir = os.path.join(tasks_dir, "text")
        with open(os.path.join(tdir, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        pinned = all(man["files"].get(k) == v for k, v in DATA_PINS.items())

        train_in = os.path.join(tdir, "train.in")
        train_key = os.path.join(tdir, "train.key")
        dev_in = os.path.join(tdir, "dev.in")
        dev_key = os.path.join(tdir, "dev.key")
        y_dev = [r[0] for r in _records(dev_key)]
        n_dev = len(y_dev)

        teacher_w = os.path.join(wd, "teacher.weights.bin")
        kn_train = os.path.join(ROOT, "runner", "candidates", "label-kn", "train.py")
        subprocess.run([sys.executable, "-s", "-P", kn_train, card_path, train_in, train_key, teacher_w], check=True)

        lkn = DT.parse_lkn1_weights(teacher_w)
        exact_dist = DT.distill_kn_model(lkn["gamma"], lkn["a"], lkn["order"], lkn["C"])
        exact_w = os.path.join(wd, "exact_kn_lut.weights.bin")
        DT.pack_knl1_weights(exact_dist, vocab_bytes, out_path=exact_w)

        cand_train = os.path.join(ROOT, "runner", "candidates", "label-kn-lut", "train.py")
        cand1_w = os.path.join(wd, "cand1.weights.bin")
        cand2_w = os.path.join(wd, "cand2.weights.bin")
        subprocess.run([sys.executable, "-s", "-P", cand_train, card_path, train_in, train_key, cand1_w], check=True)
        subprocess.run([sys.executable, "-s", "-P", cand_train, card_path, train_in, train_key, cand2_w], check=True)
        reproduce_identical = (_sha256(cand1_w) == _sha256(cand2_w))
        exact_weights_identical = (_sha256(cand1_w) == _sha256(exact_w))

        seqs_tr = KN.sequences(card, _records(train_in), _records(train_key))
        stu_bytes, search_table, chosen_cfg, stu_dist = DT.search_compact_student(card, seqs_tr)
        stu_w = os.path.join(wd, "student_kn_pruned.weights.bin")
        with open(stu_w, "wb") as fh:
            fh.write(stu_bytes)

        teacher_c = os.path.join(ROOT, "runner", "candidates", "label-kn", "infer.c")
        cand_c = os.path.join(ROOT, "runner", "candidates", "label-kn-lut", "infer.c")
        distill_c = os.path.join(ROOT, "distill", "infer_kn_lut.c")

        t_res = DO.meter_c_binary(ROOT, teacher_c, teacher_w, dev_in, n_dev, y_dev, reps=2)
        t_preds = t_res.pop("preds")
        t_res["ir_per_item_with_startup"] = t_res["ir_n"] / float(n_dev)
        t_res["weights_bytes"] = os.path.getsize(teacher_w)

        r1 = DO.meter_c_binary(ROOT, cand_c, cand1_w, dev_in, n_dev, y_dev, teacher_preds=t_preds, reps=2)
        e_preds = r1.pop("preds")
        r1["ir_per_item_with_startup"] = r1["ir_n"] / float(n_dev)
        r1["weights_bytes"] = os.path.getsize(cand1_w)
        r1["distill_stats"] = exact_dist["stats"]

        r2 = DO.meter_c_binary(ROOT, distill_c, stu_w, dev_in, n_dev, y_dev, teacher_preds=t_preds, reps=2)
        r2.pop("preds")
        r2["ir_per_item_with_startup"] = r2["ir_n"] / float(n_dev)
        r2["weights_bytes"] = os.path.getsize(stu_w)
        r2["chosen_cfg"] = chosen_cfg
        r2["distill_stats"] = stu_dist["stats"]

        nat_bin = os.path.join(wd, "distill_nat")
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-o", nat_bin, distill_c], check=True)
        nat_run = subprocess.run([nat_bin, exact_w, dev_in, str(n_dev)], capture_output=True, check=True)
        nat_preds = [x[0] for x in DO._unpack_records_bytes(nat_run.stdout)]
        candidate_matches_distill = (nat_preds == e_preds)

        pts = [
            {"name": "teacher", "dev_acc": t_res["dev_acc"], "ir_per_item": t_res["ir_per_item"]},
            {"name": "exact_kn_lut", "dev_acc": r1["dev_acc"], "ir_per_item": r1["ir_per_item"]},
            {"name": "student_kn_pruned", "dev_acc": r2["dev_acc"], "ir_per_item": r2["ir_per_item"]},
        ]
        return {
            "task": "text",
            "split": "dev",
            "pinned": bool(pinned),
            "train_items": int(len(seqs_tr)),
            "dev_items": int(n_dev),
            "reproduce_identical": bool(reproduce_identical),
            "exact_weights_identical": bool(exact_weights_identical),
            "candidate_matches_distill": bool(candidate_matches_distill),
            "teacher": t_res,
            "candidates": {"exact_kn_lut": r1, "student_kn_pruned": r2},
            "search_table": search_table,
            "chosen_student": chosen_cfg,
            "pareto_front": [p["name"] for p in CC.pareto_front(pts)],
        }


def rule(r):
    if (not r.get("pinned") or r.get("dev_items") != 6000
            or not r.get("reproduce_identical") or not r.get("candidate_matches_distill")):
        return {"verdict": "invalid", "why": "pin, dev_items != 6000, reproduce, or candidate match check failed"}
    t = r.get("teacher") or {}
    cands = r.get("candidates") or {}
    if t.get("dev_acc", 0.0) < 0.48:
        return {"verdict": "invalid", "why": f"teacher dev_acc below 0.48: {t.get('dev_acc')}"}
    for name, m in [("teacher", t)] + list(cands.items()):
        if not (m.get("exact") and m.get("stdout_identical") and m.get("client_request_clean")
                and m.get("f052_ok") and m.get("f053_ok")):
            return {"verdict": "invalid", "why": f"counter verification failed on {name}"}

    ex = cands.get("exact_kn_lut") or {}
    st = cands.get("student_kn_pruned") or {}
    if not ex or not st:
        return {"verdict": "invalid", "why": "missing exact_kn_lut or student_kn_pruned results"}

    t_acc = float(t["dev_acc"])
    t_ir = float(t["ir_per_item"])
    t_irs = float(t["ir_per_item_with_startup"])
    t_wb = float(t["weights_bytes"])

    ex_agr = float(ex.get("agreement", 0.0))
    ex_acc = float(ex.get("dev_acc", 0.0))
    ex_ir = float(ex.get("ir_per_item", 0.0))
    ex_irs = float(ex.get("ir_per_item_with_startup", 0.0))
    ex_wb = float(ex.get("weights_bytes", 0.0))
    ex_ok = (ex_agr == 1.0 and abs(ex_acc - t_acc) <= 1e-12
             and ex_ir <= 0.05 * t_ir and ex_irs <= 0.05 * t_irs and ex_wb <= 0.25 * t_wb)

    st_acc = float(st.get("dev_acc", 0.0))
    st_ir = float(st.get("ir_per_item", 0.0))
    st_wb = float(st.get("weights_bytes", 0.0))
    st_ok = (st_acc >= t_acc - 0.010 and st_wb < ex_wb and st_ir <= 0.05 * t_ir)

    why = (
        f"teacher acc={t_acc:.4f} ir={t_ir:.1f} ir_s={t_irs:.1f} wb={t_wb:.0f}; "
        f"exact_kn_lut agr={ex_agr:.4f} acc={ex_acc:.4f} ir={ex_ir:.1f} ({ex_ir / t_ir:.4f}x) "
        f"ir_s={ex_irs:.1f} ({ex_irs / t_irs:.4f}x) wb={ex_wb:.0f} ({ex_wb / t_wb:.3f}x); "
        f"student_kn_pruned acc={st_acc:.4f} ir={st_ir:.1f} ({st_ir / t_ir:.4f}x) wb={st_wb:.0f}"
    )
    return {"verdict": "holds" if (ex_ok and st_ok) else "fails", "why": why}
