"""Fallback chains per step ("slot"), owner 2026-11-20: if a model is unavailable or a call fails, the step moves to the
next qualified filler instead of stopping. Each entry is (pool, model); "openrouter_paid" entries are used only when the
run reserved paid budget (env PAID_FALLBACK=1) and are capped in dollars by worker/ledger.py.

Order and evidence:
reader   1 cloudflare gpt-oss-120b       live reader since P7 (free; rolling 10,000 neurons a day)
         2 nvidia Nemotron 3 Ultra       reader bake 44720253829: 6/6 reads, 21 decision-kept claims (free)
         3 openrouter_paid GLM-5.3 Flash  $0.04/$0.078 per M tokens; Artificial Analysis Intelligence Index 42, highest of the
                                          flash peers (DeepSeek V4.1 Flash 39, GPT-6 Luna 34; v4.3.2): about $0.0006 a read
         4 openrouter_paid DeepSeek V4.1 Flash 1017  $0.15/$0.60; index 45, leads the peers on AA-LCR (long context) and on
                                          AA-Omniscience (hallucination): about $0.003 a read
Paid entries were chosen from published comparisons, not tested by us (owner: no spend on tests where results exist);
every read they make still passes the same script quote check and decision model, and the ledger records cost per card.

Error policy (any of these moves to the next filler): HTTP 429 (allowance spent or rate-limited upstream), 404/410
(model gone), 5xx or no status (provider or network), a 200 whose reply is empty or not the asked JSON.
"""
import json, os, random

try:
    from router import selector as _selector
except ImportError:
    import selector as _selector

SLOTS = {
    # doc job: drafter on gpt-oss-120b (Groq, then Cloudflare), then NIM Nemotron, then paid GLM-5.3 Flash
    "drafter": [("groq", "openai/gpt-oss-120b"), ("cloudflare", "@cf/openai/gpt-oss-120b"),
                ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"), ("openrouter_paid", "z-ai/glm-5.3-flash")],
    # doc job reviewer: another family than the drafter where possible; Nemotron 3.5 Super free passed P31's known-answer
    # grading 29/30 twice; paid DeepSeek V4.1 Flash 1017 last
    "reviewer": [("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"), ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
                 ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017")],
    # code job (worker/code_job.py): free Nemotron 3 Ultra first; paid DeepSeek V4.1 Flash 1017 (Deep-SWE 74.2%, its paper,
    # arXiv 2609.19969) then GLM-5.3 Flash when the run reserved paid budget
    # 2026-11-20 data: of 6 free Nemotron code attempts only the trivial canary passed the tier's review (K2, K4, K5 lacked
    # tests the job could not then write; K7 did part of the item; K10 edited the sandbox's argument path), so the paid coder
    # goes first when the run reserved paid budget; the tier's acceptance per coder model decides whether it stays
    "coder": [("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017"), ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
              ("openrouter_paid", "z-ai/glm-5.3-flash")],
    # code reviewer of another family than the first coder: gpt-oss-120b (Groq, Cloudflare), then paid GLM-5.3 Flash
    "code_reviewer": [("groq", "openai/gpt-oss-120b"), ("cloudflare", "@cf/openai/gpt-oss-120b"),
                      ("openrouter_paid", "z-ai/glm-5.3-flash")],
    "reader": [("cloudflare", "@cf/openai/gpt-oss-120b"), ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
               ("openrouter_paid", "z-ai/glm-5.3-flash"), ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017")],
}
# Paid reservations are made by the workflow's ledger spec (openrouter_paid:3:8 per research or code run); there is no
# per-slot estimate here (Gemini review F012: a reader-only table here looked like coverage it was not)


def call(engines, pool, model, prompt):
    """One call to a filler, whatever its pool; paid OpenRouter calls are allowed for this call only and recorded as
    their own pool. Reasoning models on NIM get 16,000 tokens (4,000 left Nemotron no answer, release test R1)."""
    if pool == "openrouter_paid":   # permission passed per call, not through os.environ (Gemini review F011)
        # low reasoning effort and room to answer: on code jobs both paid models spent all 8,000 tokens reasoning (2026-11-20)
        return dict(engines.call("openrouter", model, prompt, max_tokens=12000, allow_paid=True, reasoning={"effort": "low"}),
                    engine="openrouter_paid")
    if pool in ("cloudflare", "openrouter"):
        return engines.call(pool, model, prompt, max_tokens=8000 if pool == "openrouter" else 6000)
    return engines.compat_call(pool, model, prompt, max_tokens=16000)


def load_outcomes(path=None):
    """Load recorded per-(slot, pool:model) outcomes from ROUTER_OUTCOMES_JSON if present."""
    p = path or os.environ.get("ROUTER_OUTCOMES_JSON")
    if not p:
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def chain(slot, override=None, calibration=None, outcomes=None, rng=None, weights=None, decay=None):
    """The fillers to try, in order. override (pool, model) pins one filler (arm tests).
    When outcomes (or non-empty ROUTER_OUTCOMES_JSON) is provided, fillers are ranked by selector.order().
    Otherwise, if calibration is provided ((actor, slot_family) -> score), fillers are sorted descending."""
    if override:
        return [tuple(override)]
    paid = os.environ.get("PAID_FALLBACK") == "1"
    fillers = [f for f in SLOTS[slot] if paid or f[0] != "openrouter_paid"]
    if outcomes is None and calibration is None:
        loaded = load_outcomes()
        if loaded:
            outcomes = loaded
    if isinstance(outcomes, dict):
        return _selector.order(slot, fillers, outcomes, rng or random.Random(), weights=weights, decay=decay)
    if calibration is None:
        return fillers
    # Stable sort by calibration score descending; "pool:model" is the actor, slot is the family
    return sorted(fillers, key=lambda fm: calibration.get((f"{fm[0]}:{fm[1]}", slot), 0.0), reverse=True)


def run(slot, prompt, ask, parse, override=None, registry=None, outcomes=None, rng=None, weights=None, decay=None):
    """Try each filler until one returns a reply that parses. Returns (parsed or None, last reply, tries list).
    If registry is provided, record via registry.record(actor, slot_family, ok). If outcomes is provided
    (or loaded non-empty from ROUTER_OUTCOMES_JSON), rank with selector.order and update outcomes online."""
    tries, last = [], None
    eff_outcomes = outcomes
    if eff_outcomes is None and override is None:
        loaded = load_outcomes()
        if loaded:
            eff_outcomes = loaded
    for pool, model in chain(slot, override, outcomes=eff_outcomes, rng=rng, weights=weights, decay=decay):
        try:
            last = ask(pool, model, prompt)
        except Exception as e:   # GLM review F036: a missing key or unknown pool aborted the whole chain; it is a failure like any other
            last = {"ok": False, "status": None, "text": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        got = parse(last.get("text")) if last.get("ok") else None
        ok = got is not None
        tries.append({"pool": pool, "model": model, "status": last.get("status"), "ok": ok,
                      **({"error": str(last.get("error"))[:200]} if last.get("error") and not ok else {})})
        if registry is not None:
            registry.record(f"{pool}:{model}", slot, ok)
        if isinstance(eff_outcomes, dict):
            u = last.get("usage") if isinstance(last.get("usage"), dict) else {}
            toks = u.get("total_tokens")
            if toks is None:
                pt = u.get("prompt_tokens") if u.get("prompt_tokens") is not None else u.get("input_tokens")
                ct = u.get("completion_tokens") if u.get("completion_tokens") is not None else u.get("output_tokens")
                toks = (int(pt or 0) + int(ct or 0)) if (pt is not None or ct is not None) else None
            _selector.update_outcome(
                eff_outcomes, slot, pool, model, ok,
                decay=0.90 if decay is None else decay,
                latency_s=last.get("latency_s"),
                usd=u.get("cost"),
                neurons=u.get("neurons"),
                tokens=toks,
            )
        if ok:
            return got, last, tries
    return None, last, tries
