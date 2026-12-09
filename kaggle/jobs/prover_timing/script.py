"""Kaggle job (P34): how fast does Goedel-Prover-V2-8B write proof attempts on Kaggle's free T4 x2?

Input, embedded at push time: {"statements": [[name, lean_text], ...], "max_new_tokens": N}. Writes to /kaggle/working:
timing.json (saved after every step, so a timeout keeps what was measured) and proofs.json (raw outputs). Proofs are
NOT checked here (no Lean on Kaggle); the jailed checker (K147) checks them on CI. The question is cost per attempt.

Two engines, each measured on its own terms (their numbers are not the same quantity):
- vllm: all statements batched; reports batched throughput and, where vLLM exposes them, per-request times. It runs in
  a separate process with its own venv, so its torch can not break the image's torch (vllm 0.32.0 swapped torch to CUDA
  13 and broke transformers on Kaggle: sonhoang/llm-gpu-capacity, 2026-10-19) and its GPU memory is freed on exit.
- transformers: one statement at a time, in this process, after vllm's process has ended: per-attempt seconds.
"""
import base64, json, os, subprocess, sys, textwrap, time, traceback

INPUT = json.loads(base64.b64decode("__FORGE_INPUT_B64__"))
MODEL = "Goedel-LM/Goedel-Prover-V2-8B"
OUT = "/kaggle/working"
PROMPT = ("Complete the following Lean 4 code:\n\n```lean4\n{}```\n\n"   # the model card's prompt
          "Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan "
          "outlining the main proof steps and strategies.\nThe plan should highlight key ideas, intermediate lemmas, "
          "and proof structures that will guide the construction of the final formal proof.")
# Defaults, each overridable from the input (prover_batch sets its own):
VLLM_TIMEOUT = INPUT.get("vllm_timeout", 3000)   # s for install + load + generate; a guess (run 48263621712 used 947 s)
TRANSFORMERS_N = INPUT.get("transformers_n", 2)  # sequential attempts: two give per-attempt cost
# The kernel's -t limit did not stop run 48241052520: it ran past 8,400 s because the baseline had no cap (2 x 8,192
# tokens at 5.8-6.0 tok/s = 1,402 s + 1,362 s, run 48263621712). So the whole job now ends by its own budget, and each
# transformers attempt gets generate(max_time=) of what is left.
BUDGET_S = INPUT.get("budget_s", 6600)            # guess: inside lane.py's 8,400 s poll with room for install and save
T0 = time.time()


def save(rec, proofs=None):
    with open(os.path.join(OUT, "timing.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    if proofs is not None:
        with open(os.path.join(OUT, "proofs.json"), "w") as fh:
            json.dump(proofs, fh, indent=1)


def looks_like_proof(text):
    """Sanity check on fp16 output: a Lean block with a tactic proof, not noise."""
    return "```lean4" in text and ":= by" in text


VLLM_WORKER = textwrap.dedent('''
    import json, sys, time
    import vllm, torch
    from vllm import LLM, SamplingParams
    inp = json.load(open(sys.argv[1]))
    rec = {"vllm": vllm.__version__, "torch": torch.__version__}
    t = time.time()
    # fp16: T4 (compute 7.5) has no fast bf16; tensor parallel over both T4s for ~16 GB of fp16 weights.
    llm = LLM(inp["model"], dtype="half", tensor_parallel_size=2, max_model_len=inp["max_new_tokens"] + 2048,
              gpu_memory_utilization=0.92, enforce_eager=True)   # eager: CUDA-graph capture on T4 adds startup risk
    rec["load_s"] = round(time.time() - t, 1)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in inp["prompts"]]
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=inp["max_new_tokens"], seed=30)
    t = time.time()
    outs = llm.generate(texts, sp)
    rec["batch_wall_s"] = round(time.time() - t, 1)
    per = []
    for o in outs:
        m = getattr(o, "metrics", None)
        d = {"tokens": len(o.outputs[0].token_ids), "finished": o.outputs[0].finish_reason}
        for k in ("first_token_time", "finished_time", "arrival_time"):
            if m is not None and getattr(m, k, None) is not None:
                d[k] = getattr(m, k)
        per.append(d)
    rec["per_request"] = per
    rec["outputs"] = [o.outputs[0].text for o in outs]
    json.dump(rec, open(sys.argv[2], "w"))
''')


def run_vllm(rec, prompts):
    work = "/kaggle/tmp/vl"
    os.makedirs("/kaggle/tmp", exist_ok=True)
    t = time.time()
    # Kaggle's python 3.13 can not build a stdlib venv: ensurepip exits 1 (run 48214872850). uv makes the venv without
    # ensurepip and installs into it; the image's own torch stays untouched.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True, timeout=600)
    subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", sys.executable, work], check=True, timeout=600)
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", f"{work}/bin/python", "vllm"],
                   check=True, timeout=1800)
    rec["vllm_install_s"] = round(time.time() - t, 1)
    save(rec)
    with open("/kaggle/tmp/in.json", "w") as fh:
        json.dump({"model": MODEL, "prompts": prompts, "max_new_tokens": INPUT["max_new_tokens"]}, fh)
    with open("/kaggle/tmp/worker.py", "w") as fh:
        fh.write(VLLM_WORKER)
    left = max(60, VLLM_TIMEOUT - (time.time() - t))
    p = subprocess.run([f"{work}/bin/python", "/kaggle/tmp/worker.py", "/kaggle/tmp/in.json", "/kaggle/tmp/out.json"],
                       capture_output=True, text=True, timeout=left)
    rec["vllm_worker_rc"] = p.returncode
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-3000:])
    with open("/kaggle/tmp/out.json") as fh:
        return json.load(fh)


def run_transformers(rec, names, prompts, proofs):
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rec["transformers"] = {"version": transformers.__version__, "torch": torch.__version__, "per_statement": []}
    t = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
    rec["transformers"]["load_s"] = round(time.time() - t, 1)
    save(rec)
    for name, p in list(zip(names, prompts))[:TRANSFORMERS_N]:   # one at a time: per-attempt cost
        left = BUDGET_S - (time.time() - T0)
        if left < 120:
            rec["transformers"]["stopped"] = f"budget: {round(left)} s left of {BUDGET_S}"
            break
        # text first, then tokenize: apply_chat_template's return type changed in transformers 5 (return_dict=True)
        text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt")["input_ids"].to(model.device)
        t = time.time()
        out = model.generate(ids, max_new_tokens=INPUT["max_new_tokens"], do_sample=True, temperature=0.6, top_p=0.95,
                             max_time=left)
        dt = time.time() - t
        new = out[0][ids.shape[1]:]
        txt = tok.decode(new, skip_special_tokens=True)
        n = int(new.shape[0])
        rec["transformers"]["per_statement"].append(
            {"name": name, "tokens": n, "seconds": round(dt, 1), "tokens_per_s": round(n / dt, 2) if dt else None,
             "hit_cap": n >= INPUT["max_new_tokens"], "hit_time": dt >= left - 1,
             "looks_like_proof": looks_like_proof(txt)})
        proofs.append({"engine": "transformers", "name": name, "output": txt})
        save(rec, proofs)   # after every attempt


def main():
    rec = {"model": MODEL, "max_new_tokens": INPUT["max_new_tokens"], "n": len(INPUT["statements"]), "errors": []}
    try:
        rec["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception as e:   # noqa: BLE001
        rec["gpus"] = [repr(e)]
    save(rec)
    names = [n for n, _ in INPUT["statements"]]
    prompts = [PROMPT.format(text) for _, text in INPUT["statements"]]
    proofs = []
    try:
        v = run_vllm(rec, prompts)
        outs = v.pop("outputs")
        toks = sum(r["tokens"] for r in v["per_request"])
        v.update(tokens=toks, batched_tokens_per_s=round(toks / v["batch_wall_s"], 1) if v["batch_wall_s"] else None,
                 hit_cap=sum(r["finished"] == "length" for r in v["per_request"]),
                 looks_like_proof=sum(looks_like_proof(o) for o in outs))
        rec["vllm"] = v
        proofs += [{"engine": "vllm", "name": n, "output": o} for n, o in zip(names, outs)]
        save(rec, proofs)
    except Exception:   # noqa: BLE001 - recorded; the transformers baseline still runs
        rec["errors"].append({"engine": "vllm", "trace": traceback.format_exc()[-3000:]})
        save(rec, proofs)
    if TRANSFORMERS_N <= 0:
        save(rec, proofs)
        print(json.dumps({k: v for k, v in rec.items() if k != "errors"}, indent=1)[:4000])
        return
    try:
        run_transformers(rec, names, prompts, proofs)
    except Exception:   # noqa: BLE001
        rec["errors"].append({"engine": "transformers", "trace": traceback.format_exc()[-3000:]})
    save(rec, proofs)
    print(json.dumps({k: v for k, v in rec.items() if k != "errors"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
