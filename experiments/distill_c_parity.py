"""Pre-registered K609 experiment: the C emitted for the optdigits student must give the teacher's class on every dev item."""
import importlib.util, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

PLAN = (
    "Question (queue K609, zero LLM tokens): on optdigits dev, does the C emitted for the existing optdigits student "
    "(f32 exact fold of label-mlp2l, from distill_optdigits.emit_mlp2l_c) give the same class as the teacher on every dev item? "
    "The C is compiled with cc and run on dev through distill_optdigits.meter_c_binary. Pass rule fixed before run: "
    "agreement == 1.0 (agree == n). Invalid if the compile or run errors, or n is 0."
)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    out = {"experiment": "distill_c_parity"}
    try:
        DO = _load(os.path.join(HERE, "distill_optdigits.py"), "_distill_optdigits_k609")
        np = DO._ensure_numpy()
        DO._ensure_valgrind()
        B = _load(os.path.join(DO.ROOT, "tasks", "build.py"), "_tasks_build_k609")
        card_path = os.path.join(DO.ROOT, "tasks", "optdigits", "card.json")
        with tempfile.TemporaryDirectory(prefix="k609-") as wd:
            tasks_dir = os.path.join(wd, "tasks")
            cache_dir = os.path.join(wd, "cache")
            os.makedirs(tasks_dir)
            os.makedirs(cache_dir)
            B.build_label(tasks_dir, cache_dir, ["optdigits"])
            opt = os.path.join(tasks_dir, "optdigits")
            train_in, train_key = os.path.join(opt, "train.in"), os.path.join(opt, "train.key")
            dev_in, dev_key = os.path.join(opt, "dev.in"), os.path.join(opt, "dev.key")
            weights_bin = os.path.join(wd, "mlp2l.weights.bin")
            train_py = os.path.join(DO.ROOT, "runner", "candidates", "label-mlp2l", "train.py")
            subprocess.run([sys.executable, train_py, card_path, train_in, train_key, weights_bin], check=True)
            w = DO.parse_mlp2l_weights(weights_bin)
            X_tr = np.frombuffer(b"".join(DO._records(train_in)), dtype=np.uint8).reshape(-1, 64)
            _, _, (w1_lin, b1_fold) = DO.teacher_logits_numpy(w, X_tr)
            y_dev = [r[0] for r in DO._records(dev_key)]
            teacher_c = os.path.join(DO.ROOT, "runner", "candidates", "label-mlp2l", "infer.c")
            t_res = DO.meter_c_binary(DO.ROOT, teacher_c, weights_bin, dev_in, len(y_dev), y_dev, reps=1)
            t_preds = t_res.pop("preds")
            c_path = os.path.join(wd, "student_f32.c")
            with open(c_path, "w", encoding="utf-8") as fh:
                fh.write(DO.emit_mlp2l_c(w1_lin, b1_fold, w["W2"], w["b2"], w["W3"], w["b3"], quant="f32"))
            c_res = DO.meter_c_binary(DO.ROOT, c_path, weights_bin, dev_in, len(y_dev), y_dev, reps=1)
            c_preds = c_res.pop("preds")
        out.update(n=len(y_dev), agree=sum(a == b for a, b in zip(c_preds, t_preds)),
                   teacher_acc=float(t_res["dev_acc"]), c_acc=float(c_res["dev_acc"]))
    except Exception as e:  # compile or run errors: recorded, rule() says invalid
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def rule(r):
    if r.get("error") or not r.get("n"):
        return {"verdict": "invalid", "why": f"no parity result: {r.get('error', 'n is 0')}"}
    if r["agree"] == r["n"]:
        return {"verdict": "holds", "why": f"C agrees with teacher on all {r['n']} dev items"}
    return {"verdict": "fails", "why": f"C agrees on {r['agree']} of {r['n']} dev items"}
