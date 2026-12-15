"""Zero-token lossless backoff-pruning distillation and compact student search for text Kneser-Ney (queue P19)."""
import importlib.util
import os
import struct
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from distill.optdigits import _read_records_bytes, _unpack_records_bytes, meter_c_binary  # noqa: E402, F401

MAGIC_LKN1 = 0x314E4B4C
MAGIC_KNL1 = 0x314C4E4B
HASH_MUL = 0x9E3779B97F4A7C15
DEFAULT_VOCAB = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def kn_key(seq):
    k = len(seq) << 56
    for i, b in enumerate(seq):
        k |= (int(b) & 0xFF) << (48 - 8 * i)
    return k


def _decode_kn_key(k):
    hl = (k >> 56) & 0xFF
    return tuple((k >> (48 - 8 * j)) & 0xFF for j in range(hl))


def parse_lkn1_weights(raw_or_path):
    """Unpack label-kn LKN1 weights preserving exact float32 gamma and a values."""
    if isinstance(raw_or_path, (bytes, bytearray)):
        raw = bytes(raw_or_path)
    else:
        with open(raw_or_path, "rb") as fh:
            raw = fh.read()
    if len(raw) < 20:
        raise ValueError("LKN1 weights too small")
    magic, order, C, nc, ng = struct.unpack_from("<5I", raw, 0)
    if magic != MAGIC_LKN1 or not (1 <= order <= 7) or not (1 <= C <= 255) or len(raw) != 20 + 12 * (nc + ng):
        raise ValueError(f"invalid LKN1 header/size: magic={hex(magic)} order={order} C={C} nc={nc} ng={ng}")
    off = 20
    gamma = {}
    for _ in range(nc):
        k, g = struct.unpack_from("<Qf", raw, off)
        gamma[_decode_kn_key(k)] = g
        off += 12
    a = {}
    for _ in range(ng):
        k, v = struct.unpack_from("<Qf", raw, off)
        a[_decode_kn_key(k)] = v
        off += 12
    return {"order": order, "C": C, "gamma": gamma, "a": a}


def distill_kn_model(gamma, a, order, C, max_len=None, min_ctx_count=None, ctx_counts=None):
    """Exact bottom-up DP + lossless backoff pruning (+ optional student pruning) -> MAGIC_KNL1 structure."""
    by_h = {}
    for gram, aval in a.items():
        by_h.setdefault(gram[:-1], []).append((gram[-1], float(aval)))

    unif = [1.0 / float(C)] * C
    probs, best_by_ctx = {}, {}
    if () not in gamma:
        probs[()] = list(unif)
        best_by_ctx[()] = 0

    for h in sorted(gamma.keys(), key=lambda x: (len(x), x)):
        if len(h) > order - 1:
            continue
        base = unif
        if h:
            for l in range(len(h) - 1, -1, -1):
                suf = h[len(h) - l:] if l else ()
                if suf in probs:
                    base = probs[suf]
                    break
        gv = float(gamma[h])
        p = [gv * pv for pv in base]
        for w, av in by_h.get(h, ()):
            p[w] = av + p[w]
        probs[h] = p
        b1 = 0
        for w in range(1, C):
            if p[w] > p[b1]:
                b1 = w
        best_by_ctx[h] = b1

    valid_ctx = {
        h for h in best_by_ctx
        if (max_len is None or len(h) <= max_len)
        and (not h or min_ctx_count is None or (ctx_counts or {}).get(h, 0) >= min_ctx_count)
    }
    valid_ctx.add(())

    default_cls = best_by_ctx[()]
    kept = {}
    for h in sorted(valid_ctx, key=lambda x: (len(x), x)):
        if not h:
            continue
        parent = ()
        for l in range(len(h) - 1, -1, -1):
            suf = h[len(h) - l:] if l else ()
            if suf in valid_ctx:
                parent = suf
                break
        if best_by_ctx[h] != best_by_ctx[parent]:
            kept[h] = best_by_ctx[h]

    lut1 = [kept.get((c,), default_cls) for c in range(C)]
    lut2 = [kept.get((c1, c2), lut1[c2]) for c1 in range(C) for c2 in range(C)]

    out_order = order if max_len is None else min(order, max_len + 1)
    kept_long = sorted((h, pred) for h, pred in kept.items() if 3 <= len(h) <= out_order - 1)
    if not kept_long:
        tab_size, shift, table = 0, 0, []
    else:
        tab_size = 16
        while tab_size < int(len(kept_long) * 2.1):
            tab_size <<= 1
        shift = 64 - (tab_size.bit_length() - 1)
        mask = tab_size - 1
        table = [0] * tab_size
        for h, pred in kept_long:
            k = kn_key(h)
            idx = ((k * HASH_MUL) & 0xFFFFFFFFFFFFFFFF) >> shift
            while table[idx] != 0:
                idx = (idx + 1) & mask
            table[idx] = k | (pred & 0xFF)

    wbytes = 24 + 8 * tab_size + C + C * C + C
    return {
        "order": out_order,
        "C": C,
        "default_cls": default_cls,
        "tab_size": tab_size,
        "shift": shift,
        "table": table,
        "lut1": lut1,
        "lut2": lut2,
        "stats": {
            "nc_total": len(best_by_ctx),
            "nc_valid": len(valid_ctx),
            "nc_kept": len(kept),
            "n_long": len(kept_long),
            "tab_size": tab_size,
            "load_factor": (len(kept_long) / float(tab_size)) if tab_size else 0.0,
            "weights_bytes": wbytes,
        },
    }


def pack_knl1_weights(distilled, vocab_bytes, out_path=None):
    """Pack MAGIC_KNL1 binary from distilled structure and raw vocab bytes."""
    C = int(distilled["C"])
    vb = bytes(vocab_bytes)
    if len(vb) != C:
        raise ValueError(f"vocab_bytes len {len(vb)} != C {C}")
    hdr = struct.pack(
        "<6I",
        MAGIC_KNL1,
        int(distilled["order"]),
        C,
        int(distilled["tab_size"]),
        int(distilled["shift"]),
        int(distilled["default_cls"]),
    )
    tab = distilled["table"]
    tab_bytes = struct.pack(f"<{len(tab)}Q", *tab) if tab else b""
    body = hdr + tab_bytes + bytes(distilled["lut1"]) + bytes(distilled["lut2"]) + vb
    if out_path is not None:
        with open(out_path, "wb") as fh:
            fh.write(body)
    return body


def eval_knl1_python(raw_or_path, items):
    """Pure-Python reference evaluator matching distill/infer_kn_lut.c bit-for-bit."""
    if isinstance(raw_or_path, (bytes, bytearray)):
        raw = bytes(raw_or_path)
    else:
        with open(raw_or_path, "rb") as fh:
            raw = fh.read()
    magic, order, C, tab_size, shift, def_cls = struct.unpack_from("<6I", raw, 0)
    if magic != MAGIC_KNL1:
        raise ValueError(f"bad magic {hex(magic)}")
    off = 24
    tab = struct.unpack_from(f"<{tab_size}Q", raw, off) if tab_size else ()
    off += 8 * tab_size
    lut1 = raw[off:off + C]
    off += C
    lut2 = raw[off:off + C * C]
    off += C * C
    vocab = raw[off:off + C]
    cls = [-1] * 256
    for i, b in enumerate(vocab):
        cls[b] = i
    max_hl = order - 1
    mask = tab_size - 1 if tab_size else 0
    preds = []
    for xi in items:
        if len(xi) < max_hl:
            raise ValueError("input record shorter than order - 1")
        b = [cls[xi[len(xi) - max_hl + j]] for j in range(max_hl)]
        if min(b) < 0:
            raise ValueError("byte outside vocab")
        if max_hl == 0:
            preds.append(def_cls)
        elif max_hl == 1:
            preds.append(lut1[b[0]])
        else:
            pred = None
            if tab_size:
                for hl in range(max_hl, 2, -1):
                    key = kn_key(b[max_hl - hl:])
                    idx = ((key * HASH_MUL) & 0xFFFFFFFFFFFFFFFF) >> shift
                    for _ in range(tab_size):
                        slot = tab[idx]
                        if slot == 0:
                            break
                        if (slot & ~0xFF) == key:
                            pred = slot & 0xFF
                            break
                        idx = (idx + 1) & mask
                    if pred is not None:
                        break
            if pred is None:
                pred = lut2[b[max_hl - 2] * C + b[max_hl - 1]]
            preds.append(pred)
    return preds


def _load_kn_train():
    p = os.path.join(REPO, "runner", "candidates", "label-kn", "train.py")
    spec = importlib.util.spec_from_file_location("_label_kn_train", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ctx_counts_from_raw(raw):
    ctx_cnt = {}
    for k in range(1, len(raw)):
        for gram, c in raw[k].items():
            h = gram[:-1]
            ctx_cnt[h] = ctx_cnt.get(h, 0) + c
    return ctx_cnt


def train_kn_and_counts(seqs, C, orders=(3, 4, 5, 6, 7), tune_frac=0.2, chosen_order=None):
    """Train Kneser-Ney counts/model with f32 rounding matching LKN1 weights."""
    kn = _load_kn_train()
    if chosen_order is None:
        cut = len(seqs) - int(round(tune_frac * len(seqs)))
        raw_t, cont_t = kn.counts(seqs[:cut], max(orders))
        best = None
        for N in orders:
            a_t, g_t = kn.model(raw_t, cont_t, N, C)
            acc = sum(kn.predict(a_t, g_t, N, C, s[:-1]) == s[-1] for s in seqs[cut:]) / float(len(seqs) - cut)
            if best is None or acc > best[1]:
                best = (N, acc)
        N = best[0]
    else:
        N = chosen_order
    raw, cont = kn.counts(seqs, N)
    a_raw, g_raw = kn.model(raw, cont, N, C)
    a_f32 = {k: _f32(v) for k, v in a_raw.items()}
    g_f32 = {k: _f32(v) for k, v in g_raw.items()}
    return N, a_f32, g_f32, _ctx_counts_from_raw(raw)


def search_compact_student(
    card,
    seqs,
    orders=(3, 4, 5, 6, 7),
    tune_frac=0.2,
    grid=((4, 2), (4, 3), (4, 5), (5, 2), (5, 3), (5, 5), (5, 10)),
    max_acc_drop=0.005,
):
    """Select compact pruned KNL1 student strictly on train's internal tuning split, then refit on 100% train."""
    kn = _load_kn_train()
    C = int(card["classes"])
    vocab_bytes = bytes(ord(ch) for ch in card["class_chars"])
    cut = len(seqs) - int(round(tune_frac * len(seqs)))
    fit_seqs, tune_seqs = seqs[:cut], seqs[cut:]
    raw_fit, cont_fit = kn.counts(fit_seqs, max(orders))
    best = None
    for N in orders:
        a_t, g_t = kn.model(raw_fit, cont_fit, N, C)
        acc = sum(kn.predict(a_t, g_t, N, C, s[:-1]) == s[-1] for s in tune_seqs) / float(len(tune_seqs))
        if best is None or acc > best[1]:
            best = (N, acc)
    N = best[0]
    a_fit, g_fit = kn.model(raw_fit, cont_fit, N, C)
    a_f32 = {k: _f32(v) for k, v in a_fit.items()}
    g_f32 = {k: _f32(v) for k, v in g_fit.items()}
    ctx_cnt_fit = _ctx_counts_from_raw(raw_fit[:N + 1])

    tune_x = [bytes(vocab_bytes[b] for b in s[:-1]) for s in tune_seqs]
    tune_y = [s[-1] for s in tune_seqs]

    t_dist = distill_kn_model(g_f32, a_f32, N, C)
    t_bytes = pack_knl1_weights(t_dist, vocab_bytes)
    t_preds = eval_knl1_python(t_bytes, tune_x)
    t_tune_acc = sum(p == y for p, y in zip(t_preds, tune_y)) / float(len(tune_y))

    table = []
    for max_l, min_c in grid:
        st_dist = distill_kn_model(g_f32, a_f32, N, C, max_len=max_l, min_ctx_count=min_c, ctx_counts=ctx_cnt_fit)
        st_bytes = pack_knl1_weights(st_dist, vocab_bytes)
        preds = eval_knl1_python(st_bytes, tune_x)
        acc = sum(p == y for p, y in zip(preds, tune_y)) / float(len(tune_y))
        agr = sum(p == tp for p, tp in zip(preds, t_preds)) / float(len(tune_y))
        table.append({
            "max_len": max_l,
            "min_ctx_count": min_c,
            "tune_acc": acc,
            "tune_agreement": agr,
            "nc_kept": st_dist["stats"]["nc_kept"],
            "weights_bytes": st_dist["stats"]["weights_bytes"],
        })

    qualifying = [r for r in table if r["tune_acc"] >= t_tune_acc - float(max_acc_drop)]
    if qualifying:
        chosen = min(qualifying, key=lambda r: (r["weights_bytes"], -r["tune_acc"], -r["tune_agreement"]))
    else:
        chosen = max(table, key=lambda r: (r["tune_acc"], -r["weights_bytes"]))

    _, a_full, g_full, ctx_cnt_full = train_kn_and_counts(seqs, C, orders=orders, chosen_order=N)
    full_dist = distill_kn_model(
        g_full, a_full, N, C,
        max_len=chosen["max_len"],
        min_ctx_count=chosen["min_ctx_count"],
        ctx_counts=ctx_cnt_full,
    )
    full_bytes = pack_knl1_weights(full_dist, vocab_bytes)
    chosen_cfg = dict(chosen, order=N, teacher_tune_acc=t_tune_acc, full_weights_bytes=len(full_bytes), full_nc_kept=full_dist["stats"]["nc_kept"])
    return full_bytes, table, chosen_cfg, full_dist
