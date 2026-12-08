"""Kaggle job (P34): how fast does Goedel-Prover-V2-8B write proof attempts on Kaggle's free T4 x2?

Runs on Kaggle (kaggle/run.py pushes it). Input, embedded at push time: {"statements": [[name, lean_text], ...],
"max_new_tokens": N}. Writes /kaggle/working/timing.json (engine, load time, per-statement tokens and seconds, aggregate
tokens/s) and proofs.json (raw outputs). Proofs are NOT checked here: there is no Lean on Kaggle; the Forge's jailed
checker (K147) checks them on CI. The question this answers is cost per attempt, which decides whether self-hosting a
prover fits P34 (the model card's outputs run to 32K tokens per attempt, 40K with two self-correction rounds).
"""
import base64, json, os, subprocess, sys, time, traceback

INPUT = json.loads(base64.b64decode("__FORGE_INPUT_B64__"))
MODEL = "Goedel-LM/Goedel-Prover-V2-8B"
OUT = "/kaggle/working"
# The model card's prompt: a lean4 block ending in sorry, and a request for a proof plan before the proof.
PROMPT = ("Complete the following Lean 4 code:\n\n```lean4\n{}```\n\n"
          "Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan "
          "outlining the main proof steps and strategies.\nThe plan should highlight key ideas, intermediate lemmas, "
          "and proof structures that will guide the construction of the final formal proof.")
rec = {"model": MODEL, "max_new_tokens": INPUT["max_new_tokens"], "n": len(INPUT["statements"]), "engine": None,
       "errors": []}


def gpu_info():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception as e:   # noqa: BLE001 - record, don't stop
        return [repr(e)]


def save(proofs):
    with open(os.path.join(OUT, "timing.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    with open(os.path.join(OUT, "proofs.json"), "w") as fh:
        json.dump(proofs, fh, indent=1)


def run_vllm(prompts):
    t = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True, timeout=1800)
    rec["install_s"] = round(time.time() - t, 1)
    from vllm import LLM, SamplingParams
    t = time.time()
    # fp16: T4 (compute 7.5) has no fast bf16; tensor_parallel over both T4s for 16 GB of fp16 weights.
    llm = LLM(MODEL, dtype="half", tensor_parallel_size=2, max_model_len=INPUT["max_new_tokens"] + 2048,
              gpu_memory_utilization=0.92, enforce_eager=True)
    rec["load_s"] = round(time.time() - t, 1)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=INPUT["max_new_tokens"], seed=30)
    t = time.time()
    outs = llm.generate(texts, sp)
    wall = time.time() - t
    per = [{"tokens": len(o.outputs[0].token_ids), "finished": o.outputs[0].finish_reason} for o in outs]
    return [o.outputs[0].text for o in outs], per, wall


def run_transformers(prompts):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
    rec["load_s"] = round(time.time() - t, 1)
    texts, per, wall = [], [], 0.0
    for p in prompts:   # one at a time: the sequential baseline
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        t = time.time()
        out = model.generate(ids, max_new_tokens=INPUT["max_new_tokens"], do_sample=True, temperature=0.6, top_p=0.95)
        dt = time.time() - t
        wall += dt
        new = out[0][ids.shape[1]:]
        texts.append(tok.decode(new, skip_special_tokens=True))
        per.append({"tokens": int(new.shape[0]), "seconds": round(dt, 1),
                    "finished": "length" if new.shape[0] >= INPUT["max_new_tokens"] else "stop"})
    return texts, per, wall


def main():
    rec["gpus"] = gpu_info()
    names = [n for n, _ in INPUT["statements"]]
    prompts = [PROMPT.format(text) for _, text in INPUT["statements"]]
    texts = per = None
    for name, fn in (("vllm", run_vllm), ("transformers", run_transformers)):
        try:
            texts, per, wall = fn(prompts)
            rec["engine"] = name
            break
        except Exception:   # noqa: BLE001 - the fallback is part of the measurement
            rec["errors"].append({"engine": name, "trace": traceback.format_exc()[-2000:]})
    if texts is None:
        save([]); raise SystemExit("no engine ran")
    toks = sum(p["tokens"] for p in per)
    rec.update(per_statement=[dict(name=n, **p) for n, p in zip(names, per)], generate_wall_s=round(wall, 1),
               tokens=toks, tokens_per_s=round(toks / wall, 1) if wall else None,
               hit_cap=sum(p["finished"] == "length" for p in per))
    save([{"name": n, "output": t} for n, t in zip(names, texts)])
    print(json.dumps({k: v for k, v in rec.items() if k != "errors"}, indent=1))


main()
