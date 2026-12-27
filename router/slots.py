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
import json, os, random, tempfile

try:
    from router import selector as _selector
except ImportError:
    import selector as _selector

SLOTS = {
    # 2026-12-26 shift: NIM answers 404 "Function ... Not found for account" for nemotron-3-ultra-550b-a55b since 2026-12-23
    # (worker-runs ledger/calls.jsonl: 26 of 245 NIM Nemotron calls 404 on 12-23, 181/181 on 12-24, 136/136 on 12-25), and
    # every code run without reserved paid or Anthropic calls ended "coder gave no usable reply" (worker no-edit runs 75 on
    # 12-24, 71 on 12-25, against 22 and 17 PRs). GLM-5.3 Flash on the same NIM key answered 253 of 324 calls 12-24..25
    # (the rest 504 or no status), so it goes just before Nemotron in the coder chain, the only chain with no other free filler (drafter and
    # reader have gpt-oss first, the doc reviewer a free OpenRouter Nemotron next); Nemotron stays in case NIM restores it.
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
    # 2026-12-16 (owner: use Haiku while the OpenRouter credit is empty; order by data): Claude Haiku 5.5 first when the run
    # reserved Anthropic calls. Evidence: verified code passes 34 of 258 runs 1-11 Dec, 32 of them with paid DeepSeek, then
    # 1 of 59 on free Nemotron alone after the OpenRouter credit ran out on 12 Dec (audit/notes/2026-12-16/paid-outage-code-
    # pass.md, pilot branch); published coding scores put Haiku 5.5 and DeepSeek V4.1 Flash level (Vals coding 57.1 vs 54.6;
    # vals.ai comparison, Dec 2026) at about the same cost per coder call (~$0.004 at the median 10.4k in / 6.3k out). The
    # selector (ROUTER_OUTCOMES_JSON) reorders by measured verified passes per cost once it has outcomes.
    "coder": [("anthropic", "claude-haiku-5-5"), ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017"),
              ("nvidia", "z-ai/glm-5.3-flash"), ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
              ("openrouter_paid", "z-ai/glm-5.3-flash")],
    # code reviewer of another family than the first coder: gpt-oss-120b (Groq, Cloudflare), then NIM step-5/kimi, then
    # paid GLM-5.3 Flash. Step-5 and kimi led until 2026-12-27: 0 ok of 7 each (12-26) and 0 of 6 each (12-27 ledger,
    # worker-runs ledger/calls.jsonl), every call a 504 at a median 302 s; rule from shift 12-26: 0 of >=5 -> behind gpt-oss.
    "code_reviewer": [("groq", "openai/gpt-oss-120b"), ("cloudflare", "@cf/openai/gpt-oss-120b"),
                      ("nvidia", "stepfun-ai/step-5-preview"), ("nvidia", "moonshotai/kimi-k3.1-pro"),
                      ("openrouter_paid", "z-ai/glm-5.3-flash")],
    "reader": [("cloudflare", "@cf/openai/gpt-oss-120b"), ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
               ("openrouter_paid", "z-ai/glm-5.3-flash"), ("openrouter_paid", "deepseek/deepseek-v4.1-flash-1017")],
}
# Paid reservations are made by the workflow's ledger spec (openrouter_paid:3:8 per research or code run); there is no
# per-slot estimate here (Gemini review F012: a reader-only table here looked like coverage it was not)


# Settings per free NIM model, as the proposer already asks GLM-5.3 Flash (runner/proposals/propose.py SECOND_ARGS):
# streamed, so NVIDIA's endpoint does not cut a silent request (engines._stream_h), and at low reasoning effort, since at full
# effort it uses up its tokens before answering code jobs. Measured on worker-runs ledger/calls.jsonl: as coder, asked plainly
# at full effort after #813 (12-25 17:40Z to 21:30Z), GLM gave a usable reply on 2 of 18 calls: 10 ended 504 at 302 s, and of
# the 8 answered, 4 used all 16,000 tokens and 2 more did not parse. Asked by the proposer streamed at low effort on 12-25, it
# answered 217 of 232 calls (median 194 s, longest 391 s); 11 still ended 504 at about 302 s, so low effort likely does more
# of the work than the stream. A streamed NIM reply carries no usage and an empty one counts as not ok. Nemotron 3 Ultra
# keeps the plain call (404 since 12-23).
NIM_ARGS = {"z-ai/glm-5.3-flash": {"stream": True, "effort": "low"}}


def call(engines, pool, model, prompt):
    """One call to a filler, whatever its pool; paid OpenRouter calls are allowed for this call only and recorded as
    their own pool. Reasoning models on NIM get 16,000 tokens (4,000 left Nemotron no answer, release test R1), and the
    settings in NIM_ARGS."""
    if pool == "openrouter_paid":   # permission passed per call, not through os.environ (Gemini review F011)
        # low reasoning effort and room to answer: on code jobs both paid models spent all 8,000 tokens reasoning (2026-11-20)
        return dict(engines.call("openrouter", model, prompt, max_tokens=12000, allow_paid=True, reasoning={"effort": "low"}),
                    engine="openrouter_paid")
    if pool == "anthropic":   # allowed only when the run reserved Anthropic calls (ROUTER_PAID_CALLS; engines.paid_slot)
        return engines.anthropic_call(model, prompt, max_tokens=12000)
    if pool in ("cloudflare", "openrouter"):
        return engines.call(pool, model, prompt, max_tokens=8000 if pool == "openrouter" else 6000)
    return engines.compat_call(pool, model, prompt, max_tokens=16000, **(NIM_ARGS.get(model, {}) if pool == "nvidia" else {}))


def _json_safe_outcomes(outcomes):
    out = {}
    for k, v in (outcomes or {}).items():
        if isinstance(k, tuple) and len(k) == 3 and isinstance(v, dict):
            out.setdefault(str(k[0]), {})[f"{k[1]}:{k[2]}"] = v
        elif isinstance(v, dict) and all(isinstance(sv, dict) for sv in v.values()):
            slot_map = out.setdefault(str(k), {})
            for sk, sv in v.items():
                sk_str = f"{sk[0]}:{sk[1]}" if isinstance(sk, tuple) and len(sk) == 2 else str(sk)
                slot_map[sk_str] = sv
        else:
            out[str(k)] = v
    return out


def save_outcomes(outcomes, path=None):
    """Persist outcomes dict to ROUTER_OUTCOMES_JSON (or path) atomically when configured."""
    p = path or os.environ.get("ROUTER_OUTCOMES_JSON")
    if not p or not isinstance(outcomes, dict):
        return False
    parent = os.path.dirname(os.path.abspath(p)) or "."
    tmp = None
    try:
        os.makedirs(parent, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=parent, delete=False, encoding="utf-8") as fh:
            tmp = fh.name
            json.dump(_json_safe_outcomes(outcomes), fh, indent=2)
        os.replace(tmp, p)
        return True
    except OSError:
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False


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


def allowed(pool):
    """Paid pools only when this run reserved them: openrouter_paid via PAID_FALLBACK=1 (the claim's reservation);
    anthropic when ROUTER_PAID_CALLS names it and the key is present. Unreserved paid fillers are dropped, not tried and
    failed, so they cost nothing and don't count as outages in the selector's outcomes."""
    if pool == "openrouter_paid":
        return os.environ.get("PAID_FALLBACK") == "1"
    if pool == "anthropic":
        names = {x.strip().partition(":")[0] for x in os.environ.get("ROUTER_PAID_CALLS", "").split(",")}
        return "anthropic" in names and bool(os.environ.get("CLAUDE_API_KEY"))
    return True


BREAKER_FAILS, BREAKER_PROBE = 2.0, 0.1   # decayed API-failure count, probe share: hypothesis, to tune by data (queue P40 slice 2 replaces it with the register)


def _tripped(slot, filler, outcomes, rng):
    """Circuit breaker: a filler whose recent calls nearly all failed at the API goes to the END of the chain, except
    on a 1-in-10 probe so its recovery is seen. Measured 2026-12-16: after the OpenRouter credit ran out (403 on every
    call since 12 Dec), the selector still ranked both paid OpenRouter fillers above Claude Haiku (draft artifact of
    worker run 49759999124: tries nemotron, glm 403, deepseek 403, then Haiku), because a failed call records $0 and
    the decayed failure count (api_fails 2.1-6.1, api_passes 0) left them looking cheap and possibly available."""
    rec = _selector._lookup(slot, filler[0], filler[1], outcomes)
    fails, passes = float(rec.get("api_fails", 0) or 0), float(rec.get("api_passes", 0) or 0)
    return fails >= BREAKER_FAILS and passes < 0.5 and rng.random() >= BREAKER_PROBE


def chain(slot, override=None, calibration=None, outcomes=None, rng=None, weights=None, decay=None):
    """The fillers to try, in order. override (pool, model) pins one filler (arm tests).
    When outcomes (or non-empty ROUTER_OUTCOMES_JSON) is provided, fillers are ranked by selector.order().
    Otherwise, if calibration is provided ((actor, slot_family) -> score), fillers are sorted descending."""
    if override:
        return [tuple(override)]
    fillers = [f for f in SLOTS[slot] if allowed(f[0])]
    if outcomes is None and calibration is None:
        loaded = load_outcomes()
        if loaded:
            outcomes = loaded
    if isinstance(outcomes, dict):
        rng = rng or random.Random()
        mine = outcomes.get(slot, {})
        if not isinstance(mine, dict) or any(not isinstance(v, dict) for v in mine.values()):
            return fillers   # {"coder": null} or a null entry: the selector ordered on nothing; static order, as promised below
        try:   # a well-formed JSON file of the wrong shape must not crash a draft: fall back to the static order
            ranked = _selector.order(slot, fillers, outcomes, rng, weights=weights, decay=decay)
            dead = [f for f in ranked if _tripped(slot, f, outcomes, rng)]
            return [f for f in ranked if f not in dead] + dead
        except (TypeError, ValueError, AttributeError, KeyError):   # PR #544 review: {"coder": null} raised TypeError
            return fillers
    if calibration is None:
        return fillers
    # Stable sort by calibration score descending; "pool:model" is the actor, slot is the family
    return sorted(fillers, key=lambda fm: calibration.get((f"{fm[0]}:{fm[1]}", slot), 0.0), reverse=True)


REQUEST_AT_FAULT = (400, 413, 422)   # the provider answered and refused this very request (too long, malformed)


def no_answer(tries):
    """What a run() without a usable reply says about the providers, as the prefix of the reason: "quota: " when every filler's
    allowance is spent, "outage: " when no filler answered at all, "" when one did (its reply was not usable, or it refused
    this request). 2026-12-22 to 26: 117 of 228 code attempts met only 404, 403 and 504, and each counted as a failed job."""
    s = [t.get("status") for t in tries]
    if all(x == 429 for x in s):
        return "quota: "
    return "" if any(x == 200 or x in REQUEST_AT_FAULT for x in s) else "outage: "


def run(slot, prompt, ask, parse, override=None, registry=None, outcomes=None, rng=None, weights=None, decay=None):
    """Try each filler until one returns a reply that parses. Returns (parsed or None, last reply, tries list).
    If registry is provided, record via registry.record(actor, slot_family, ok). If outcomes is provided
    (or ROUTER_OUTCOMES_JSON is set), rank with selector.order, update outcomes online, and persist back to disk."""
    tries, last = [], None
    eff_outcomes, persist = outcomes, False
    if eff_outcomes is None and override is None:
        loaded = load_outcomes()
        if loaded is not None:
            eff_outcomes, persist = loaded, True
        elif os.environ.get("ROUTER_OUTCOMES_JSON"):
            eff_outcomes, persist = {}, True
    chain_outcomes = eff_outcomes if eff_outcomes else None
    try:
        for pool, model in chain(slot, override, outcomes=chain_outcomes, rng=rng, weights=weights, decay=decay):
            try:
                last = ask(pool, model, prompt)
            except Exception as e:   # GLM review F036: a missing key or unknown pool aborted the whole chain; it is a failure like any other
                last = {"ok": False, "status": None, "text": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            got = parse(last.get("text")) if last.get("ok") else None
            ok = got is not None
            if isinstance(last, dict):
                last.setdefault("slot", slot)
                last["parse_ok"] = ok
            tries.append({"pool": pool, "model": model, "slot": slot, "status": last.get("status"), "ok": ok, "parse_ok": ok,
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
                smap = eff_outcomes.get(slot) if isinstance(eff_outcomes.get(slot), dict) else {}
                slot_vals = list(smap.values()) + [
                    v for tk, v in eff_outcomes.items() if isinstance(tk, tuple) and len(tk) == 3 and tk[0] == slot
                ]
                factorized = any(isinstance(v, dict) and ("api_passes" in v or "api_fails" in v) for v in slot_vals)
                _selector.update_outcome(
                    eff_outcomes, slot, pool, model, None if factorized else ok,
                    decay=0.90 if decay is None else decay,
                    api_ok=ok if factorized else None,
                    latency_s=last.get("latency_s"),
                    usd=u.get("cost"),
                    neurons=u.get("neurons"),
                    tokens=toks,
                )
            if ok:
                return got, last, tries
        return None, last, tries
    finally:
        if persist and tries and isinstance(eff_outcomes, dict):
            save_outcomes(eff_outcomes)
