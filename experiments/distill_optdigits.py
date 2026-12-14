"""Pre-registered P19 experiment: zero-token plain-C distillation of label-mlp2l on optdigits."""
import importlib.util, json, os, shutil, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"
DATA_PINS = {
    "dev.in": "78cb337315bc25c685218580b4dd22f555a1b6354256c89dd5453be88da6d483",
    "dev.key": "c4d6a7b1f2847cc256e2cdc6647ccf05f5634cb47173eddbdc37265814f458a5",
    "train.in": "28ffad9620e10ac48d4e2cffe12ca482b644140198514f99da9d8ee9ae2a7e0d",
    "train.key": "0a62505a925d91b0a1213c7043946547802f940d419ad023fba92a810e4f506f",
}

PLAN = (
    "Question (queue P19, zero LLM tokens): Can deterministic algebraic C compilation + quantized/student distillation "
    "in distill/optdigits.py replicate runner/candidates/label-mlp2l on optdigits dev (n=956) at <=0.25x its "
    "instructions/item (4x+ speedup) with zero dev/test leakage? Train label-mlp2l on optdigits train (n=2,867) only, "
    "then synthesize without seeing dev: (1) exact_f32 (folded ordinal T1, baked float32 weights, zero-skip), "
    "(2) exact_i16 (folded T1, fixed-point int16 weights/int32 accumulators, zero-skip), and (3) student_distilled "
    "(smallest-MAC 1-hidden-layer student from H in {12,16,20,24} x {f32,i16} chosen on internal 85/15 split of train, "
    "trained with soft teacher logits + hard labels, refit on 100% train). Meter teacher + all 3 C binaries on dev "
    "(n=956) with counter/count.py --reps 2. Decision rule fixed before run: invalid if data pins fail, dev_items != 956, "
    "teacher dev_acc < 0.97, or any counter exact/stdout_identical/F052/F053 check fails; holds iff >=1 distilled "
    "candidate has agreement >= 0.980, dev_acc >= teacher.dev_acc - 0.005, and ir_per_item <= 0.25 * teacher.ir_per_item; "
    "fails otherwise."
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
        d = tempfile.mkdtemp(prefix="distill-np-")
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


def run():
    np = _ensure_numpy()
    _ensure_valgrind()
    DO = _load(os.path.join(ROOT, "distill", "optdigits.py"), "_distill_optdigits")
    B = _load(os.path.join(ROOT, "tasks", "build.py"), "_tasks_build")
    card_path = os.path.join(ROOT, "tasks", "optdigits", "card.json")
    with open(card_path, encoding="utf-8") as fh:
        card = json.load(fh)

    with tempfile.TemporaryDirectory(prefix="p19-work-") as wd:
        tasks_dir = os.path.join(wd, "tasks")
        cache_dir = os.path.join(wd, "cache")
        os.makedirs(tasks_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
        B.build_label(tasks_dir, cache_dir, ["optdigits"])
        opt_dir = os.path.join(tasks_dir, "optdigits")
        with open(os.path.join(opt_dir, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        pinned = all(man["files"].get(k) == v for k, v in DATA_PINS.items())

        train_in = os.path.join(opt_dir, "train.in")
        train_key = os.path.join(opt_dir, "train.key")
        dev_in = os.path.join(opt_dir, "dev.in")
        dev_key = os.path.join(opt_dir, "dev.key")

        weights_bin = os.path.join(wd, "mlp2l.weights.bin")
        train_py = os.path.join(ROOT, "runner", "candidates", "label-mlp2l", "train.py")
        subprocess.run([sys.executable, train_py, card_path, train_in, train_key, weights_bin], check=True)

        w_dict = DO.parse_mlp2l_weights(weights_bin)
        X_tr = np.frombuffer(b"".join(_records(train_in)), dtype=np.uint8).reshape(-1, 64)
        y_tr = np.array([r[0] for r in _records(train_key)], dtype=np.int64)
        y_dev = [r[0] for r in _records(dev_key)]

        t_logits_tr, fold_err, (w1_lin, b1_fold) = DO.teacher_logits_numpy(w_dict, X_tr)

        teacher_c = os.path.join(ROOT, "runner", "candidates", "label-mlp2l", "infer.c")
        t_res = DO.meter_c_binary(ROOT, teacher_c, weights_bin, dev_in, len(y_dev), y_dev, reps=2)
        t_preds = t_res.pop("preds")

        cands = {}
        exact_f32_c = os.path.join(wd, "exact_f32.c")
        with open(exact_f32_c, "w", encoding="utf-8") as fh:
            fh.write(DO.emit_mlp2l_c(w1_lin, b1_fold, w_dict["W2"], w_dict["b2"], w_dict["W3"], w_dict["b3"], quant="f32"))
        r1 = DO.meter_c_binary(ROOT, exact_f32_c, weights_bin, dev_in, len(y_dev), y_dev, teacher_preds=t_preds, reps=2)
        r1.pop("preds")
        cands["exact_f32"] = r1

        exact_i16_c = os.path.join(wd, "exact_i16.c")
        with open(exact_i16_c, "w", encoding="utf-8") as fh:
            fh.write(DO.emit_mlp2l_c(w1_lin, b1_fold, w_dict["W2"], w_dict["b2"], w_dict["W3"], w_dict["b3"], quant="i16"))
        r2 = DO.meter_c_binary(ROOT, exact_i16_c, weights_bin, dev_in, len(y_dev), y_dev, teacher_preds=t_preds, reps=2)
        r2.pop("preds")
        cands["exact_i16"] = r2

        stu_src, search_table, chosen_cfg = DO.search_students(X_tr, y_tr, t_logits_tr, widths=(12, 16, 20, 24), quants=("f32", "i16"), seed=1)
        stu_c = os.path.join(wd, "student_distilled.c")
        with open(stu_c, "w", encoding="utf-8") as fh:
            fh.write(stu_src)
        r3 = DO.meter_c_binary(ROOT, stu_c, weights_bin, dev_in, len(y_dev), y_dev, teacher_preds=t_preds, reps=2)
        r3.pop("preds")
        r3["chosen_cfg"] = chosen_cfg
        cands["student_distilled"] = r3

        return {
            "task": "optdigits",
            "split": "dev",
            "pinned": bool(pinned),
            "train_items": int(len(y_tr)),
            "dev_items": int(len(y_dev)),
            "t1_fold_max_abs_err": float(fold_err),
            "teacher": t_res,
            "candidates": cands,
            "search_table": search_table,
            "chosen_student": chosen_cfg,
        }


def rule(r):
    if not r.get("pinned") or r.get("dev_items") != 956:
        return {"verdict": "invalid", "why": "optdigits pin check or dev_items != 956 failed"}
    t = r.get("teacher") or {}
    cands = r.get("candidates") or {}
    if t.get("dev_acc", 0.0) < 0.97:
        return {"verdict": "invalid", "why": f"teacher dev_acc below 0.97: {t.get('dev_acc')}"}
    all_parts = [("teacher", t)] + list(cands.items())
    for name, m in all_parts:
        if not (m.get("exact") and m.get("stdout_identical") and m.get("client_request_clean")
                and m.get("f052_ok") and m.get("f053_ok")):
            return {"verdict": "invalid", "why": f"counter verification failed on {name}"}
    t_ir = float(t["ir_per_item"])
    t_acc = float(t["dev_acc"])
    winners = []
    parts_summary = []
    for name, m in cands.items():
        agr = float(m.get("agreement", 0.0))
        acc = float(m.get("dev_acc", 0.0))
        ir = float(m.get("ir_per_item", 0.0))
        ratio = ir / t_ir if t_ir > 0 else 999.0
        parts_summary.append(f"{name}: agr={agr:.4f}, acc={acc:.4f}, ir={ir:.0f} ({ratio:.3f}x)")
        if agr >= 0.980 and acc >= t_acc - 0.005 and ir <= 0.25 * t_ir:
            winners.append((ir, name))
    summary = f"teacher acc={t_acc:.4f} ir={t_ir:.0f}; " + "; ".join(parts_summary)
    if winners:
        winners.sort()
        return {"verdict": "holds", "why": f"{winners[0][1]} met all P19 thresholds ({summary})"}
    return {"verdict": "fails", "why": f"no candidate met agreement>=0.980, acc>=teacher-0.005, and ir<=0.25x ({summary})"}
