"""Pre-registered P12 experiment: zero-token confidence-gated plain-C cascades on optdigits and adult."""
import importlib.util, json, os, shutil, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMPY = "numpy==2.5.3"
DATA_PINS = {
    "optdigits": {
        "train.in": "28ffad9620e10ac48d4e2cffe12ca482b644140198514f99da9d8ee9ae2a7e0d",
        "train.key": "0a62505a925d91b0a1213c7043946547802f940d419ad023fba92a810e4f506f",
        "dev.in": "78cb337315bc25c685218580b4dd22f555a1b6354256c89dd5453be88da6d483",
        "dev.key": "c4d6a7b1f2847cc256e2cdc6647ccf05f5634cb47173eddbdc37265814f458a5",
    },
    "adult": {
        "train.in": "eea3037cb6c5af1b1f4c166654eef231bc09c1967de0efbb79d8d174dddfc0f5",
        "train.key": "660578a83db569ecb9d4bbdf8326c67be3719aa74caff7fd99b5bd6ddf4b474e",
        "dev.in": "1d82cc126651f33e9cbad4b966ffa976ed06a35e211c810f8d59bdc3b4c6271e",
        "dev.key": "7fe6acdac35eab249bfa9db27449b2bbe09fa406fdbc54dae0dce88f2cd818ec",
    },
}

PLAN = (
    "Question (queue P12, zero LLM tokens): Can confidence-gated plain-C cascades match Stage-2 accuracy while cutting "
    "instructions/item >=40% across two tasks (zero dev/test leakage)? "
    "(1) optdigits (compounding P19): Stage-1 student_distilled (H=20, f32) -> Stage-2 exact_f32, calibrating tau on "
    "internal 85/15 split of train (n=2,867) against folded teacher predictions, refit on 100% train, metered on dev (n=956). "
    "(2) adult (heterogeneous families): Stage-1 label-linear -> Stage-2 label-gbdt via MAGIC_CAS1 compose/infer_linear_gbdt.c, "
    "calibrating tau on card.json's 80/20 split of train (20,839 fit / 5,209 cal), refit on 100% train (26,048), metered on dev (n=6,513). "
    "All binaries metered with counter/count.py --reps 2. "
    "Decision rule fixed before run: invalid if any SHA-256 pin fails, dev_items mismatches (optdigits!=956 or adult!=6513), "
    "exact_f32 dev_acc < 0.97 or label-gbdt dev_acc < 0.85, or any counter exact/stdout_identical/F052/F053 check fails; "
    "holds iff BOTH tasks satisfy: optdigits cascade dev_acc >= exact_f32.dev_acc - 0.003, agreement >= 0.990, ir_per_item <= 0.55 * exact_f32.ir_per_item; "
    "AND adult cascade dev_acc >= label_gbdt.dev_acc - 0.003, agreement >= 0.970, ir_per_item <= 0.60 * label_gbdt.ir_per_item; "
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
        d = tempfile.mkdtemp(prefix="compose-np-")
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


def _clean_meter(m):
    return {k: v for k, v in m.items() if k != "preds"}


def _compact_metrics(m):
    return {
        "exact": m.get("exact"),
        "stdout_identical": m.get("stdout_identical"),
        "client_request_clean": m.get("client_request_clean"),
        "f052_ok": m.get("f052_ok"),
        "f053_ok": m.get("f053_ok"),
    }


def _all_checks_ok(m):
    return bool(
        m.get("exact")
        and m.get("stdout_identical")
        and m.get("client_request_clean")
        and m.get("f052_ok")
        and m.get("f053_ok")
    )


def run():
    np = _ensure_numpy()
    _ensure_valgrind()
    DO = _load(os.path.join(ROOT, "distill", "optdigits.py"), "_distill_optdigits")
    CC = _load(os.path.join(ROOT, "compose", "cascade.py"), "_compose_cascade")
    CO = _load(os.path.join(ROOT, "compose", "optdigits.py"), "_compose_optdigits")
    CLG = _load(os.path.join(ROOT, "compose", "linear_gbdt.py"), "_compose_linear_gbdt")
    B = _load(os.path.join(ROOT, "tasks", "build.py"), "_tasks_build")

    with tempfile.TemporaryDirectory(prefix="p12-work-") as wd:
        tasks_dir = os.path.join(wd, "tasks")
        cache_dir = os.path.join(wd, "cache")
        os.makedirs(tasks_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
        B.build_label(tasks_dir, cache_dir, ["optdigits", "adult"])

        pins_ok = {}
        for tname, expected in DATA_PINS.items():
            with open(os.path.join(tasks_dir, tname, "manifest.json"), encoding="utf-8") as fh:
                man = json.load(fh)
            pins_ok[tname] = all(man["files"].get(k) == v for k, v in expected.items())

        # ---- Task 1: optdigits (student H=20 f32 -> exact_f32) ----
        opt_card = os.path.join(ROOT, "tasks", "optdigits", "card.json")
        opt_dir = os.path.join(tasks_dir, "optdigits")
        opt_tr_in = os.path.join(opt_dir, "train.in")
        opt_tr_key = os.path.join(opt_dir, "train.key")
        opt_dev_in = os.path.join(opt_dir, "dev.in")
        opt_dev_key = os.path.join(opt_dir, "dev.key")

        mlp2l_w = os.path.join(wd, "mlp2l.weights.bin")
        mlp2l_train = os.path.join(ROOT, "runner", "candidates", "label-mlp2l", "train.py")
        subprocess.run([sys.executable, mlp2l_train, opt_card, opt_tr_in, opt_tr_key, mlp2l_w], check=True)
        w_dict = DO.parse_mlp2l_weights(mlp2l_w)

        X_opt_tr = np.frombuffer(b"".join(_records(opt_tr_in)), dtype=np.uint8).reshape(-1, 64)
        y_opt_tr = np.array([r[0] for r in _records(opt_tr_key)], dtype=np.int64)
        X_opt_dev = np.frombuffer(b"".join(_records(opt_dev_in)), dtype=np.uint8).reshape(-1, 64)
        y_opt_dev = [r[0] for r in _records(opt_dev_key)]

        t_logits_tr, fold_err, (w1_lin, b1_fold) = DO.teacher_logits_numpy(w_dict, X_opt_tr)
        t_preds_tr = np.argmax(t_logits_tr, axis=1).astype(np.int64).tolist()

        # Internal 85/15 calibration split strictly inside train (zero dev leakage)
        n_opt_sub = int(len(X_opt_tr) * 0.85)
        sub_w1, sub_b1, sub_w2, sub_b2 = DO.distill_student_numpy(
            X_opt_tr[:n_opt_sub], y_opt_tr[:n_opt_sub], t_logits_tr[:n_opt_sub], 20, seed=1
        )
        sub_s1_preds, sub_s1_margins = CO.student_margins_and_preds_numpy(
            sub_w1, sub_b1, sub_w2, sub_b2, X_opt_tr[n_opt_sub:]
        )
        opt_cal = CC.calibrate_threshold(
            sub_s1_margins,
            sub_s1_preds,
            t_preds_tr[n_opt_sub:],
            y_opt_tr[n_opt_sub:].tolist(),
            cost1=2874.0,
            cost2=8830.0,
            max_acc_drop=0.003,
            min_agreement=0.995,
        )
        tau_opt = opt_cal["tau"]

        # Refit student H=20 on 100% of optdigits train
        stu_w1, stu_b1, stu_w2, stu_b2 = DO.distill_student_numpy(X_opt_tr, y_opt_tr, t_logits_tr, 20, seed=1)

        teacher_c = os.path.join(ROOT, "runner", "candidates", "label-mlp2l", "infer.c")
        exact_f32_c = os.path.join(wd, "exact_f32.c")
        student_h20_c = os.path.join(wd, "student_h20.c")
        cascade_opt_c = os.path.join(wd, "cascade_optdigits.c")
        with open(exact_f32_c, "w", encoding="utf-8") as fh:
            fh.write(DO.emit_mlp2l_c(w1_lin, b1_fold, w_dict["W2"], w_dict["b2"], w_dict["W3"], w_dict["b3"], quant="f32"))
        with open(student_h20_c, "w", encoding="utf-8") as fh:
            fh.write(DO.emit_mlp1l_c(stu_w1, stu_b1, stu_w2, stu_b2, quant="f32", zero_skip=True))
        with open(cascade_opt_c, "w", encoding="utf-8") as fh:
            fh.write(CO.emit_optdigits_cascade_c(
                stu_w1, stu_b1, stu_w2, stu_b2,
                w1_lin, b1_fold, w_dict["W2"], w_dict["b2"], w_dict["W3"], w_dict["b3"],
                tau=tau_opt,
            ))

        m_opt_teacher = DO.meter_c_binary(ROOT, teacher_c, mlp2l_w, opt_dev_in, len(y_opt_dev), y_opt_dev, reps=2)
        t_dev_preds = m_opt_teacher.pop("preds")
        m_opt_exact = DO.meter_c_binary(ROOT, exact_f32_c, mlp2l_w, opt_dev_in, len(y_opt_dev), y_opt_dev, teacher_preds=t_dev_preds, reps=2)
        e_dev_preds = m_opt_exact.pop("preds")
        m_opt_stu = DO.meter_c_binary(ROOT, student_h20_c, mlp2l_w, opt_dev_in, len(y_opt_dev), y_opt_dev, teacher_preds=e_dev_preds, reps=2)
        s1_dev_preds = m_opt_stu.pop("preds")
        m_opt_cas = DO.meter_c_binary(ROOT, cascade_opt_c, mlp2l_w, opt_dev_in, len(y_opt_dev), y_opt_dev, teacher_preds=e_dev_preds, reps=2)
        m_opt_cas.pop("preds")

        dev_s1_p, dev_s1_m = CO.student_margins_and_preds_numpy(stu_w1, stu_b1, stu_w2, stu_b2, X_opt_dev)
        opt_diag = CC.cascade_stats(dev_s1_m, tau_opt, dev_s1_p, e_dev_preds, y_opt_dev)
        assert dev_s1_p == s1_dev_preds, "optdigits dev numpy student preds diverged from compiled C"

        # ---- Task 2: adult (label-linear -> label-gbdt via MAGIC_CAS1) ----
        ad_card_path = os.path.join(ROOT, "tasks", "adult", "card.json")
        ad_dir = os.path.join(tasks_dir, "adult")
        ad_tr_in = os.path.join(ad_dir, "train.in")
        ad_tr_key = os.path.join(ad_dir, "train.key")
        ad_dev_in = os.path.join(ad_dir, "dev.in")
        ad_dev_key = os.path.join(ad_dir, "dev.key")

        ad_tr_recs = _records(ad_tr_in)
        ad_key_recs = _records(ad_tr_key)
        y_ad_dev = [r[0] for r in _records(ad_dev_key)]

        # Card.json tuning protocol: last 20% of train.in in file order
        cut = len(ad_tr_recs) - int(len(ad_tr_recs) * 0.2)
        sub_in = os.path.join(wd, "ad_sub_train.in")
        sub_key = os.path.join(wd, "ad_sub_train.key")
        CLG.write_records(sub_in, ad_tr_recs[:cut])
        CLG.write_records(sub_key, ad_key_recs[:cut])

        lin_train = os.path.join(ROOT, "runner", "candidates", "label-linear", "train.py")
        lin_c = os.path.join(ROOT, "runner", "candidates", "label-linear", "infer.c")
        gbdt_train = os.path.join(ROOT, "runner", "candidates", "label-gbdt", "train.py")
        gbdt_c = os.path.join(ROOT, "runner", "candidates", "label-gbdt", "infer.c")
        cas_lg_c = os.path.join(ROOT, "compose", "infer_linear_gbdt.c")

        sub_lin_w = os.path.join(wd, "ad_sub_lin.bin")
        sub_gbdt_w = os.path.join(wd, "ad_sub_gbdt.bin")
        subprocess.run([sys.executable, lin_train, ad_card_path, sub_in, sub_key, sub_lin_w], check=True)
        subprocess.run([sys.executable, gbdt_train, ad_card_path, sub_in, sub_key, sub_gbdt_w], check=True)

        X_ad_val = np.frombuffer(b"".join(ad_tr_recs[cut:]), dtype=np.uint8).reshape(-1, 14)
        y_ad_val = [r[0] for r in ad_key_recs[cut:]]
        ad_val_lin_p, ad_val_lin_m = CLG.eval_linear_numpy(CLG.parse_linear_weights(sub_lin_w), X_ad_val)
        ad_val_gbdt_p = CLG.eval_gbdt_numpy(CLG.parse_gbdt_weights(sub_gbdt_w), X_ad_val)

        ad_cal = CC.calibrate_threshold(
            ad_val_lin_m,
            ad_val_lin_p,
            ad_val_gbdt_p,
            y_ad_val,
            cost1=719.0,
            cost2=7570.0,
            max_acc_drop=0.002,
            min_agreement=0.975,
        )
        tau_ad = ad_cal["tau"]

        # Refit both stages on 100% of adult train (26,048 items) and pack MAGIC_CAS1
        full_lin_w = os.path.join(wd, "ad_full_lin.bin")
        full_gbdt_w = os.path.join(wd, "ad_full_gbdt.bin")
        full_cas_w = os.path.join(wd, "ad_full_cas.bin")
        subprocess.run([sys.executable, lin_train, ad_card_path, ad_tr_in, ad_tr_key, full_lin_w], check=True)
        subprocess.run([sys.executable, gbdt_train, ad_card_path, ad_tr_in, ad_tr_key, full_gbdt_w], check=True)
        CLG.pack_cascade_weights(tau_ad, full_lin_w, full_gbdt_w, full_cas_w)

        m_ad_gbdt = DO.meter_c_binary(ROOT, gbdt_c, full_gbdt_w, ad_dev_in, len(y_ad_dev), y_ad_dev, reps=2)
        ad_gbdt_preds = m_ad_gbdt.pop("preds")
        m_ad_lin = DO.meter_c_binary(ROOT, lin_c, full_lin_w, ad_dev_in, len(y_ad_dev), y_ad_dev, teacher_preds=ad_gbdt_preds, reps=2)
        ad_lin_preds = m_ad_lin.pop("preds")
        m_ad_cas = DO.meter_c_binary(ROOT, cas_lg_c, full_cas_w, ad_dev_in, len(y_ad_dev), y_ad_dev, teacher_preds=ad_gbdt_preds, reps=2)
        m_ad_cas.pop("preds")

        X_ad_dev = np.frombuffer(b"".join(_records(ad_dev_in)), dtype=np.uint8).reshape(-1, 14)
        dev_lin_p, dev_lin_m = CLG.eval_linear_numpy(CLG.parse_linear_weights(full_lin_w), X_ad_dev)
        ad_diag = CC.cascade_stats(dev_lin_m, tau_ad, dev_lin_p, ad_gbdt_preds, y_ad_dev)
        assert dev_lin_p == ad_lin_preds, "adult dev numpy linear preds diverged from compiled C"

        return {
            "pinned": pins_ok,
            "optdigits": {
                "split": "dev",
                "train_items": int(len(y_opt_tr)),
                "cal_items": int(len(X_opt_tr) - n_opt_sub),
                "dev_items": int(len(y_opt_dev)),
                "t1_fold_max_abs_err": float(fold_err),
                "calibration": opt_cal,
                "dev_cascade_stats": opt_diag,
                "teacher": m_opt_teacher,
                "exact_f32": m_opt_exact,
                "student_h20": m_opt_stu,
                "cascade": m_opt_cas,
            },
            "adult": {
                "split": "dev",
                "train_items": int(len(ad_tr_recs)),
                "cal_items": int(len(y_ad_val)),
                "dev_items": int(len(y_ad_dev)),
                "calibration": ad_cal,
                "dev_cascade_stats": ad_diag,
                "label_linear": m_ad_lin,
                "label_gbdt": m_ad_gbdt,
                "cascade": m_ad_cas,
            },
        }


def rule(r):
    pins = r.get("pinned") or {}
    if not (pins.get("optdigits") and pins.get("adult")):
        return {"verdict": "invalid", "why": f"data pin check failed: {pins}"}

    opt = r.get("optdigits") or {}
    ad = r.get("adult") or {}
    if opt.get("dev_items") != 956 or ad.get("dev_items") != 6513:
        return {"verdict": "invalid", "why": f"dev_items mismatch: optdigits={opt.get('dev_items')} adult={ad.get('dev_items')}"}

    exact = opt.get("exact_f32") or {}
    gbdt = ad.get("label_gbdt") or {}
    if exact.get("dev_acc", 0.0) < 0.97 or gbdt.get("dev_acc", 0.0) < 0.85:
        return {"verdict": "invalid", "why": f"stage-2 baseline below floor: exact_f32={exact.get('dev_acc')} label_gbdt={gbdt.get('dev_acc')}"}

    to_check = [
        ("optdigits.teacher", opt.get("teacher") or {}),
        ("optdigits.exact_f32", exact),
        ("optdigits.student_h20", opt.get("student_h20") or {}),
        ("optdigits.cascade", opt.get("cascade") or {}),
        ("adult.label_linear", ad.get("label_linear") or {}),
        ("adult.label_gbdt", gbdt),
        ("adult.cascade", ad.get("cascade") or {}),
    ]
    for name, m in to_check:
        if not _all_checks_ok(m):
            return {"verdict": "invalid", "why": f"counter verification failed on {name}: {_compact_metrics(m)}"}

    opt_c = opt.get("cascade") or {}
    ad_c = ad.get("cascade") or {}

    opt_ir_ratio = float(opt_c["ir_per_item"]) / float(exact["ir_per_item"]) if exact.get("ir_per_item") else 999.0
    ad_ir_ratio = float(ad_c["ir_per_item"]) / float(gbdt["ir_per_item"]) if gbdt.get("ir_per_item") else 999.0

    opt_ok = (
        float(opt_c.get("dev_acc", 0.0)) >= float(exact["dev_acc"]) - 0.003
        and float(opt_c.get("agreement", 0.0)) >= 0.990
        and opt_ir_ratio <= 0.55
    )
    ad_ok = (
        float(ad_c.get("dev_acc", 0.0)) >= float(gbdt["dev_acc"]) - 0.003
        and float(ad_c.get("agreement", 0.0)) >= 0.970
        and ad_ir_ratio <= 0.60
    )

    opt_esc = (opt.get("dev_cascade_stats") or {}).get("escalation_rate", -1.0)
    ad_esc = (ad.get("dev_cascade_stats") or {}).get("escalation_rate", -1.0)
    summary = (
        f"optdigits(exact={exact['dev_acc']:.4f}@{exact['ir_per_item']:.0f}, "
        f"cas={opt_c['dev_acc']:.4f}@{opt_c['ir_per_item']:.0f} [{opt_ir_ratio:.3f}x], "
        f"agr={opt_c['agreement']:.4f}, esc={opt_esc:.3f}); "
        f"adult(gbdt={gbdt['dev_acc']:.4f}@{gbdt['ir_per_item']:.0f}, "
        f"cas={ad_c['dev_acc']:.4f}@{ad_c['ir_per_item']:.0f} [{ad_ir_ratio:.3f}x], "
        f"agr={ad_c['agreement']:.4f}, esc={ad_esc:.3f})"
    )
    if opt_ok and ad_ok:
        return {"verdict": "holds", "why": f"both optdigits and adult cascades met all P12 thresholds ({summary})"}
    failed = [n for n, ok in (("optdigits", opt_ok), ("adult", ad_ok)) if not ok]
    return {"verdict": "fails", "why": f"threshold miss on {failed} ({summary})"}
