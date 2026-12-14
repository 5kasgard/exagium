"""Zero-token plain-C distillation and algebraic lowering engine for optdigits (queue P19).

Stdlib-only for weight parsing, algebraic T1 folding, C code emission, and valgrind metering;
numpy is imported lazily inside distill_student_numpy and search_students only.
"""
import hashlib, math, os, shutil, struct, subprocess, sys, tempfile

MAGIC_TBL2 = 0x54424C32


def parse_mlp2l_weights(path):
    """Unpack label-mlp2l weights.bin -> dict(d, H1, H2, C, T1, b1, W2, b2, W3, b3)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 20:
        raise ValueError("weights file too small")
    magic, d, h1, h2, c = struct.unpack_from("<5i", raw, 0)
    if magic != MAGIC_TBL2:
        raise ValueError(f"bad magic: {hex(magic)}")
    if d < 1 or h1 < 1 or h2 < 1 or not (1 <= c <= 256):
        raise ValueError(f"bad dims: {(d, h1, h2, c)}")
    n_t1 = d * 256 * h1
    n_w2 = h1 * h2
    n_w3 = h2 * c
    expected = 20 + 4 * (n_t1 + h1 + n_w2 + h2 + n_w3 + c)
    if len(raw) != expected:
        raise ValueError(f"expected {expected} bytes, got {len(raw)}")
    vals = struct.unpack_from(f"<{ (expected - 20) // 4 }f", raw, 20)
    off = 0

    def take(n):
        nonlocal off
        s = vals[off:off + n]
        off += n
        return list(s)

    t1_flat = take(n_t1)
    t1 = [
        [[t1_flat[(j * 256 + v) * h1 + u] for u in range(h1)] for v in range(256)]
        for j in range(d)
    ]
    b1 = take(h1)
    w2_flat = take(n_w2)
    w2 = [[w2_flat[u * h2 + v] for v in range(h2)] for u in range(h1)]
    b2 = take(h2)
    w3_flat = take(n_w3)
    w3 = [[w3_flat[v * c + k] for k in range(c)] for v in range(h2)]
    b3 = take(c)
    return {"d": d, "H1": h1, "H2": h2, "C": c, "T1": t1, "b1": b1, "W2": w2, "b2": b2, "W3": w3, "b3": b3}


def fold_ordinal_t1(t1, b1, max_val=16):
    """Verify T1[j][v][u] is affine on v in 0..max_val and return (W1[d][H1], b1_folded[H1], max_abs_err)."""
    d = len(t1)
    h1 = len(b1)
    w1 = [[0.0] * h1 for _ in range(d)]
    b1_folded = list(b1)
    max_err = 0.0
    for j in range(d):
        row0 = t1[j][0]
        rowm = t1[j][max_val]
        for u in range(h1):
            b0 = row0[u]
            slope = (rowm[u] - b0) / float(max_val)
            w1[j][u] = slope
            b1_folded[u] += b0
            for v in range(max_val + 1):
                err = abs(t1[j][v][u] - (b0 + v * slope))
                if err > max_err:
                    max_err = err
    return w1, b1_folded, max_err


def _f32_lit(x):
    s = f"{float(x):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _fmt_f32(vals):
    return ", ".join(_f32_lit(x) for x in vals)


def _fmt_i16(vals):
    return ", ".join(str(int(x)) for x in vals)


def _quant_scale(mat_vals, max_q):
    m = max((abs(float(x)) for x in mat_vals), default=0.0)
    return (float(max_q) / m) if m > 0.0 else 1.0


def _pick_shift(max_abs_sum, s_in, target_max=2048.0):
    val = max_abs_sum * s_in
    sh = 0
    while (val / float(1 << sh)) > target_max and sh < 20:
        sh += 1
    return sh


def _quantize_layer(w_mat, b_vec, s_prev, max_wq=2048, target_act_q=2048.0, in_scale_bound=1.0):
    flat_w = [float(x) for row in w_mat for x in row]
    sw = _quant_scale(flat_w, max_wq)
    wq = [[int(round(float(x) * sw)) for x in row] for row in w_mat]
    eff_scale = s_prev * sw
    bq = [int(round(float(b) * eff_scale)) for b in b_vec]
    cols = len(b_vec)
    max_col_sum = 0.0
    for u in range(cols):
        s = abs(float(b_vec[u])) + in_scale_bound * sum(abs(float(row[u])) for row in w_mat)
        if s > max_col_sum:
            max_col_sum = s
    sh = _pick_shift(max_col_sum, eff_scale, target_max=target_act_q)
    s_next = eff_scale / float(1 << sh)
    return wq, bq, sh, s_next


_C_PREAMBLE = """#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? (size_t)*n : 1);
    if (!b) { fprintf(stderr, "oom\\n"); exit(3); }
    if (*n && fread(b, 1, (size_t)*n, f) != (size_t)*n) { fprintf(stderr, "short read %s\\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\\n"); exit(3); }
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, unsigned char v) {
    unsigned char h[5] = {1, 0, 0, 0, v};
    fwrite(h, 1, 5, f);
}
"""


def emit_mlp2l_c(w1, b1, w2, b2, w3, b3, quant="f32", zero_skip=True):
    """Emit standalone plain C inference for folded D -> H1 -> H2 -> C network."""
    d, h1 = len(w1), len(b1)
    h2, c = len(b2), len(b3)
    if quant not in ("f32", "i16"):
        raise ValueError(f"unsupported quant: {quant!r}")

    if quant == "f32":
        w1_flat = [x for row in w1 for x in row]
        w2_flat = [x for row in w2 for x in row]
        w3_flat = [x for row in w3 for x in row]
        arrays = f"""
static const float W1[{d * h1}] = {{{_fmt_f32(w1_flat)}}};
static const float B1[{h1}] = {{{_fmt_f32(b1)}}};
static const float W2[{h1 * h2}] = {{{_fmt_f32(w2_flat)}}};
static const float B2[{h2}] = {{{_fmt_f32(b2)}}};
static const float W3[{h2 * c}] = {{{_fmt_f32(w3_flat)}}};
static const float B3[{c}] = {{{_fmt_f32(b3)}}};
"""
        l1_body = (
            "            unsigned char px = xi[j];\n"
            + ("            if (px) {\n" if zero_skip else "")
            + f"                const float pf = (float)px;\n"
            + f"                const float *w = W1 + j * {h1};\n"
            + f"                for (int u = 0; u < {h1}; u++) a1[u] += pf * w[u];\n"
            + ("            }\n" if zero_skip else "")
        )
        body = f"""
        float a1[{h1}], a2[{h2}], logits[{c}];
        for (int u = 0; u < {h1}; u++) a1[u] = B1[u];
        for (int j = 0; j < {d}; j++) {{
{l1_body}        }}
        for (int v = 0; v < {h2}; v++) a2[v] = B2[v];
        for (int u = 0; u < {h1}; u++) {{
            float hu = a1[u];
            if (hu > 0.0f) {{
                const float *w = W2 + u * {h2};
                for (int v = 0; v < {h2}; v++) a2[v] += hu * w[v];
            }}
        }}
        for (int k = 0; k < {c}; k++) logits[k] = B3[k];
        for (int v = 0; v < {h2}; v++) {{
            float hv = a2[v];
            if (hv > 0.0f) {{
                const float *w = W3 + v * {c};
                for (int k = 0; k < {c}; k++) logits[k] += hv * w[k];
            }}
        }}
        unsigned char best = 0;
        for (int k = 1; k < {c}; k++) if (logits[k] > logits[best]) best = (unsigned char)k;
        put_rec(stdout, best);
"""
    else:
        w1q, b1q, sh1, s1 = _quantize_layer(w1, b1, 1.0, max_wq=1024, target_act_q=1024.0, in_scale_bound=16.0)
        w2q, b2q, sh2, s2 = _quantize_layer(w2, b2, s1, max_wq=1024, target_act_q=1024.0, in_scale_bound=1.0)
        w3q, b3q, _, _ = _quantize_layer(w3, b3, s2, max_wq=1024, target_act_q=1e9, in_scale_bound=1.0)
        arrays = f"""
static const int16_t W1[{d * h1}] = {{{_fmt_i16([x for row in w1q for x in row])}}};
static const int32_t B1[{h1}] = {{{_fmt_i16(b1q)}}};
static const int16_t W2[{h1 * h2}] = {{{_fmt_i16([x for row in w2q for x in row])}}};
static const int32_t B2[{h2}] = {{{_fmt_i16(b2q)}}};
static const int16_t W3[{h2 * c}] = {{{_fmt_i16([x for row in w3q for x in row])}}};
static const int32_t B3[{c}] = {{{_fmt_i16(b3q)}}};
"""
        l1_body = (
            "            unsigned char px = xi[j];\n"
            + ("            if (px) {\n" if zero_skip else "")
            + f"                const int32_t pv = (int32_t)px;\n"
            + f"                const int16_t *w = W1 + j * {h1};\n"
            + f"                for (int u = 0; u < {h1}; u++) a1[u] += pv * (int32_t)w[u];\n"
            + ("            }\n" if zero_skip else "")
        )
        body = f"""
        int32_t a1[{h1}], a2[{h2}], logits[{c}];
        for (int u = 0; u < {h1}; u++) a1[u] = B1[u];
        for (int j = 0; j < {d}; j++) {{
{l1_body}        }}
        for (int v = 0; v < {h2}; v++) a2[v] = B2[v];
        for (int u = 0; u < {h1}; u++) {{
            if (a1[u] > 0) {{
                const int32_t hu = a1[u] >> {sh1};
                if (hu) {{
                    const int16_t *w = W2 + u * {h2};
                    for (int v = 0; v < {h2}; v++) a2[v] += hu * (int32_t)w[v];
                }}
            }}
        }}
        for (int k = 0; k < {c}; k++) logits[k] = B3[k];
        for (int v = 0; v < {h2}; v++) {{
            if (a2[v] > 0) {{
                const int32_t hv = a2[v] >> {sh2};
                if (hv) {{
                    const int16_t *w = W3 + v * {c};
                    for (int k = 0; k < {c}; k++) logits[k] += hv * (int32_t)w[k];
                }}
            }}
        }}
        unsigned char best = 0;
        for (int k = 1; k < {c}; k++) if (logits[k] > logits[best]) best = (unsigned char)k;
        put_rec(stdout, best);
"""

    return f"""{_C_PREAMBLE}{arrays}
int main(int argc, char **argv) {{
    if (argc != 4) {{ fprintf(stderr, "usage: infer weights.bin in.rec N\\n"); return 2; }}
    (void)argv[1];
    long nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {{
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != {d}) {{ fprintf(stderr, "item %ld is %u bytes, not {d}\\n", i, k); return 3; }}
{body}    }}
    free(x);
    return 0;
}}
"""


def emit_mlp1l_c(w1, b1, w2, b2, quant="f32", zero_skip=True):
    """Emit compact standalone plain C inference for distilled D -> H -> C network."""
    d, h = len(w1), len(b1)
    c = len(b2)
    if quant not in ("f32", "i16"):
        raise ValueError(f"unsupported quant: {quant!r}")

    if quant == "f32":
        w1_flat = [x for row in w1 for x in row]
        w2_flat = [x for row in w2 for x in row]
        arrays = f"""
static const float W1[{d * h}] = {{{_fmt_f32(w1_flat)}}};
static const float B1[{h}] = {{{_fmt_f32(b1)}}};
static const float W2[{h * c}] = {{{_fmt_f32(w2_flat)}}};
static const float B2[{c}] = {{{_fmt_f32(b2)}}};
"""
        l1_body = (
            "            unsigned char px = xi[j];\n"
            + ("            if (px) {\n" if zero_skip else "")
            + "                const float pf = (float)px;\n"
            + f"                const float *w = W1 + j * {h};\n"
            + f"                for (int u = 0; u < {h}; u++) a1[u] += pf * w[u];\n"
            + ("            }\n" if zero_skip else "")
        )
        body = f"""
        float a1[{h}], logits[{c}];
        for (int u = 0; u < {h}; u++) a1[u] = B1[u];
        for (int j = 0; j < {d}; j++) {{
{l1_body}        }}
        for (int k = 0; k < {c}; k++) logits[k] = B2[k];
        for (int u = 0; u < {h}; u++) {{
            float hu = a1[u];
            if (hu > 0.0f) {{
                const float *w = W2 + u * {c};
                for (int k = 0; k < {c}; k++) logits[k] += hu * w[k];
            }}
        }}
        unsigned char best = 0;
        for (int k = 1; k < {c}; k++) if (logits[k] > logits[best]) best = (unsigned char)k;
        put_rec(stdout, best);
"""
    else:
        w1q, b1q, sh1, s1 = _quantize_layer(w1, b1, 1.0, max_wq=1024, target_act_q=1024.0, in_scale_bound=16.0)
        w2q, b2q, _, _ = _quantize_layer(w2, b2, s1, max_wq=1024, target_act_q=1e9, in_scale_bound=1.0)
        arrays = f"""
static const int16_t W1[{d * h}] = {{{_fmt_i16([x for row in w1q for x in row])}}};
static const int32_t B1[{h}] = {{{_fmt_i16(b1q)}}};
static const int16_t W2[{h * c}] = {{{_fmt_i16([x for row in w2q for x in row])}}};
static const int32_t B2[{c}] = {{{_fmt_i16(b2q)}}};
"""
        l1_body = (
            "            unsigned char px = xi[j];\n"
            + ("            if (px) {\n" if zero_skip else "")
            + "                const int32_t pv = (int32_t)px;\n"
            + f"                const int16_t *w = W1 + j * {h};\n"
            + f"                for (int u = 0; u < {h}; u++) a1[u] += pv * (int32_t)w[u];\n"
            + ("            }\n" if zero_skip else "")
        )
        body = f"""
        int32_t a1[{h}], logits[{c}];
        for (int u = 0; u < {h}; u++) a1[u] = B1[u];
        for (int j = 0; j < {d}; j++) {{
{l1_body}        }}
        for (int k = 0; k < {c}; k++) logits[k] = B2[k];
        for (int u = 0; u < {h}; u++) {{
            if (a1[u] > 0) {{
                const int32_t hu = a1[u] >> {sh1};
                if (hu) {{
                    const int16_t *w = W2 + u * {c};
                    for (int k = 0; k < {c}; k++) logits[k] += hu * (int32_t)w[k];
                }}
            }}
        }}
        unsigned char best = 0;
        for (int k = 1; k < {c}; k++) if (logits[k] > logits[best]) best = (unsigned char)k;
        put_rec(stdout, best);
"""

    return f"""{_C_PREAMBLE}{arrays}
int main(int argc, char **argv) {{
    if (argc != 4) {{ fprintf(stderr, "usage: infer weights.bin in.rec N\\n"); return 2; }}
    (void)argv[1];
    long nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {{
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != {d}) {{ fprintf(stderr, "item %ld is %u bytes, not {d}\\n", i, k); return 3; }}
{body}    }}
    free(x);
    return 0;
}}
"""


def _read_records_bytes(path):
    with open(path, "rb") as fh:
        data = fh.read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def teacher_logits_numpy(w_dict, X):
    import numpy as np
    t1 = np.array(w_dict["T1"], dtype=np.float32)
    b1 = np.array(w_dict["b1"], dtype=np.float32)
    w2 = np.array(w_dict["W2"], dtype=np.float32)
    b2 = np.array(w_dict["b2"], dtype=np.float32)
    w3 = np.array(w_dict["W3"], dtype=np.float32)
    b3 = np.array(w_dict["b3"], dtype=np.float32)
    w1, b1f, err = fold_ordinal_t1(w_dict["T1"], w_dict["b1"])
    w1_arr = np.array(w1, dtype=np.float32)
    b1f_arr = np.array(b1f, dtype=np.float32)
    a1 = X.astype(np.float32) @ w1_arr + b1f_arr
    h1 = np.maximum(a1, 0.0)
    a2 = h1 @ w2 + b2
    h2 = np.maximum(a2, 0.0)
    return (h2 @ w3 + b3), float(err), (w1, b1f)


def distill_student_numpy(X_tr, y_tr, teacher_logits_tr, H, seed=1, temp=2.0, alpha=0.7, epochs=60, lr=4e-3, batch=64):
    """Train 1-hidden-layer student (D -> H -> C) on TRAIN split only using soft teacher logits + hard labels."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n, d = X_tr.shape
    c = int(teacher_logits_tr.shape[1])

    mu = X_tr.astype(np.float32).mean(axis=0)
    sd = X_tr.astype(np.float32).std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = (X_tr.astype(np.float32) - mu) / sd

    ts = teacher_logits_tr.astype(np.float32) / float(temp)
    ts -= ts.max(axis=1, keepdims=True)
    p_teach = np.exp(ts)
    p_teach /= p_teach.sum(axis=1, keepdims=True)

    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.uniform(-1, 1, (H, c)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(c, dtype=np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    l2 = 1e-4

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy, pt = Z[idx], y_tr[idx], p_teach[idx]
            bs = float(len(idx))
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0.0)
            logits = h1 @ W2 + b2

            # Soft KL gradient
            ls = logits / float(temp)
            ls -= ls.max(axis=1, keepdims=True)
            ps_t = np.exp(ls)
            ps_t /= ps_t.sum(axis=1, keepdims=True)
            g_kl = alpha * float(temp) * (ps_t - pt) / bs

            # Hard CE gradient
            lh = logits - logits.max(axis=1, keepdims=True)
            ps_h = np.exp(lh)
            ps_h /= ps_h.sum(axis=1, keepdims=True)
            ps_h[np.arange(len(yy)), yy] -= 1.0
            g_ce = (1.0 - alpha) * ps_h / bs

            g_logits = (g_kl + g_ce).astype(np.float32)
            grad_W2 = h1.T @ g_logits + l2 * W2
            grad_b2 = g_logits.sum(axis=0)
            gh1 = (g_logits @ W2.T) * (a1 > 0.0)
            grad_W1 = z.T @ gh1 + l2 * W1
            grad_b1 = gh1.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)

    # Fold standardization (x - mu)/sd directly into raw pixel weights so infer.c operates on raw uint8 pixels
    W1_raw = (W1 / sd[:, None]).astype(np.float32)
    b1_raw = (b1 - (mu / sd) @ W1).astype(np.float32)
    return W1_raw.tolist(), b1_raw.tolist(), W2.tolist(), b2.tolist()


def _eval_mlp1l_python(w1, b1, w2, b2, X, quant="f32"):
    import numpy as np
    if quant == "f32":
        a1 = X.astype(np.float32) @ np.array(w1, dtype=np.float32) + np.array(b1, dtype=np.float32)
        h1 = np.maximum(a1, 0.0)
        logits = h1 @ np.array(w2, dtype=np.float32) + np.array(b2, dtype=np.float32)
        return logits.argmax(axis=1)
    w1q, b1q, sh1, s1 = _quantize_layer(w1, b1, 1.0, max_wq=1024, target_act_q=1024.0, in_scale_bound=16.0)
    w2q, b2q, _, _ = _quantize_layer(w2, b2, s1, max_wq=1024, target_act_q=1e9, in_scale_bound=1.0)
    a1 = X.astype(np.int64) @ np.array(w1q, dtype=np.int64) + np.array(b1q, dtype=np.int64)
    h1 = np.where(a1 > 0, a1 >> sh1, 0)
    logits = h1 @ np.array(w2q, dtype=np.int64) + np.array(b2q, dtype=np.int64)
    return logits.argmax(axis=1)


def search_students(X_train, y_train, teacher_logits_train, widths=(12, 16, 20, 24), quants=("f32", "i16"), seed=1):
    """Search distilled (H, quant) students on an internal 85/15 split of train (zero dev/test leakage), then refit winner on 100% of train."""
    import numpy as np
    n = len(X_train)
    cut = int(0.85 * n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    tr_idx, va_idx = perm[:cut], perm[cut:]
    X_sub, y_sub, t_sub = X_train[tr_idx], y_train[tr_idx], teacher_logits_train[tr_idx]
    X_val, y_val, t_val = X_train[va_idx], y_train[va_idx], teacher_logits_train[va_idx]
    t_val_preds = t_val.argmax(axis=1)
    d = X_train.shape[1]
    c = teacher_logits_train.shape[1]
    nonzero_frac = float((X_train != 0).mean())

    table = []
    for H in widths:
        w1, b1, w2, b2 = distill_student_numpy(X_sub, y_sub, t_sub, H, seed=seed)
        for q in quants:
            preds = _eval_mlp1l_python(w1, b1, w2, b2, X_val, quant=q)
            agr = float((preds == t_val_preds).mean())
            acc = float((preds == y_val).mean())
            est_macs = int(round((d * nonzero_frac * H) + H * c))
            table.append({"H": int(H), "quant": q, "sub_val_agreement": agr, "sub_val_acc": acc, "est_macs": est_macs})

    eligible = [r for r in table if r["sub_val_agreement"] >= 0.985]
    chosen = min(eligible, key=lambda r: (r["est_macs"], -r["sub_val_agreement"])) if eligible else max(
        table, key=lambda r: (r["sub_val_agreement"], -r["est_macs"])
    )
    w1, b1, w2, b2 = distill_student_numpy(X_train, y_train, teacher_logits_train, chosen["H"], seed=seed)
    c_src = emit_mlp1l_c(w1, b1, w2, b2, quant=chosen["quant"], zero_skip=True)
    return c_src, table, chosen


def meter_c_binary(repo, c_path, weights_path, in_rec, n_items, y_true, teacher_preds=None, reps=2):
    """Compile plain C binary with gcc -O2 and verify + meter on dev via counter/count.py."""
    count_py = os.path.join(repo, "counter", "count.py")
    if not os.path.isfile(count_py):
        raise RuntimeError(f"counter/count.py not found under {repo}")
    with tempfile.TemporaryDirectory(prefix="distill-meter-") as wd:
        bin_path = os.path.join(wd, "infer")
        comp = subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-o", bin_path, c_path, "-lm"], capture_output=True, text=True)
        if comp.returncode != 0:
            raise RuntimeError(f"gcc failed on {c_path}: {comp.stderr[-1000:]}")
        empty_rec = os.path.join(wd, "empty.rec")
        open(empty_rec, "wb").close()

        nat0 = subprocess.run([bin_path, weights_path, empty_rec, "0"], capture_output=True)
        f053_ok = (nat0.returncode == 0 and nat0.stdout == b"")

        nat_n = subprocess.run([bin_path, weights_path, in_rec, str(n_items)], capture_output=True)
        if nat_n.returncode != 0:
            raise RuntimeError(f"native run failed: {nat_n.stderr.decode(errors='replace')[-500:]}")
        nat_sha_n = hashlib.sha256(nat_n.stdout).hexdigest()
        nat_sha_0 = hashlib.sha256(nat0.stdout).hexdigest()

        # Unpack 1-byte predictions
        preds = [r[0] for r in _unpack_records_bytes(nat_n.stdout)]
        if len(preds) != n_items:
            raise RuntimeError(f"expected {n_items} predictions, got {len(preds)}")
        scores = [1 if int(p) == int(y) else 0 for p, y in zip(preds, y_true)]
        acc = sum(scores) / float(n_items)
        se = math.sqrt(acc * (1.0 - acc) / float(n_items))

        def run_count(rec_file, count_n):
            r = subprocess.run(
                [sys.executable, "-I", count_py, "--reps", str(reps), "--stdout-record",
                 "--input", bin_path, "--input", weights_path, "--input", rec_file, "--",
                 "./" + os.path.basename(bin_path), os.path.basename(weights_path), os.path.basename(rec_file), str(count_n)],
                capture_output=True, text=True, timeout=600,
            )
            if r.returncode != 0:
                raise RuntimeError(f"counter/count.py failed (exit {r.returncode}): {r.stderr[-1000:]}")
            import json as _json
            return _json.loads(r.stdout)

        rec_n = run_count(in_rec, n_items)
        rec_0 = run_count(empty_rec, 0)
        vn, v0 = rec_n["verdict"], rec_0["verdict"]
        cn, c0 = rec_n["reps"][0]["counts"], rec_0["reps"][0]["counts"]
        f052_ok = (
            rec_n["reps"][0]["stdout_sha256"] == nat_sha_n
            and rec_0["reps"][0]["stdout_sha256"] == nat_sha_0
        )
        exact = bool(vn["exact"] and v0["exact"])
        stdout_identical = bool(vn["stdout_identical"] and v0["stdout_identical"])
        no_client = (vn["client_request_code"] == [] and v0["client_request_code"] == [])
        ir_n, ir_0 = cn["Ir"], c0["Ir"]
        d1_n, d1_0 = cn["D1mr"], c0["D1mr"]
        dl_n, dl_0 = cn["DLmr"], c0["DLmr"]

        out = {
            "c_bytes": os.path.getsize(c_path),
            "c_lines": sum(1 for _ in open(c_path, encoding="utf-8")),
            "dev_acc": acc,
            "se": se,
            "ir_n": ir_n,
            "ir_0": ir_0,
            "ir_per_item": (ir_n - ir_0) / float(n_items),
            "d1mr_per_item": (d1_n - d1_0) / float(n_items),
            "dlmr_per_item": (dl_n - dl_0) / float(n_items),
            "exact": exact,
            "stdout_identical": stdout_identical,
            "client_request_clean": no_client,
            "f052_ok": f052_ok,
            "f053_ok": f053_ok,
            "preds": preds,
        }
        if teacher_preds is not None:
            both_right = teacher_only = student_only = both_wrong = agree = 0
            for tp, sp, y in zip(teacher_preds, preds, y_true):
                if tp == sp:
                    agree += 1
                tr, sr = (tp == y), (sp == y)
                if tr and sr:
                    both_right += 1
                elif tr:
                    teacher_only += 1
                elif sr:
                    student_only += 1
                else:
                    both_wrong += 1
            out["agreement"] = agree / float(n_items)
            out["both_right"] = both_right
            out["teacher_only"] = teacher_only
            out["student_only"] = student_only
            out["both_wrong"] = both_wrong
        return out


def _unpack_records_bytes(raw):
    out, i = [], 0
    while i < len(raw):
        k = struct.unpack_from("<I", raw, i)[0]
        if i + 4 + k > len(raw):
            raise ValueError("truncated record stream")
        out.append(raw[i + 4:i + 4 + k])
        i += 4 + k
    return out
