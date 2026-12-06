```hypothesis
Family: label-fm (factorization machine with 8-dimensional embeddings).
Why: Adult dataset has known feature interactions (e.g., education×occupation, marital-status×relationship) that logistic regression misses. FM captures pairwise interactions with O(d·k) parameters, staying fast at inference.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the approach is not justified.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored float; categorical -> one-hot over training values.
Model: w0 + sum(w_i*z_i) + 1/2*sum_f((sum_i z_i*V_{i,f})^2 - sum_i z_i^2*V_{i,f}^2).
Exported as per-byte lookup tables: int32 magic 0x464D0001, d_in, d_emb, C; float32 w0;
float32 lin[d_in][256]; float32 emb[d_in][256][d_emb]; float32 emb_sq[d_in][256][d_emb]."""
import json, math, struct, sys

import numpy as np

D_EMB = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d_in = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Build encoding matrices per column and track feature indices
    enc = []          # list of (256, feat_per_col) float64
    col_feat_start = []
    feat_col = []     # feature index -> column
    feat_is_ordinal = []
    for j, t in enumerate(types):
        col_feat_start.append(sum(E.shape[1] for E in enc))
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]          # (256,1)
            enc.append(E)
            feat_col.extend([j] * E.shape[1])
            feat_is_ordinal.extend([True] * E.shape[1])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            feat_col.extend([j] * E.shape[1])
            feat_is_ordinal.extend([False] * E.shape[1])
    k = sum(E.shape[1] for E in enc)

    # Design matrix Z (n, k)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # FM parameters
    w0 = np.float32(0.0)
    w = np.zeros(k, np.float32)
    V = (rng.normal(0, 0.01, (k, D_EMB))).astype(np.float32)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]                 # (b, k)
            yy = y[idx]                # (b,)

            # Forward
            linear = z @ w + w0                    # (b,)
            A = z @ V                              # (b, D_EMB)
            B = (z * z) @ (V * V)                  # (b, D_EMB)
            inter = 0.5 * np.sum(A * A - B, axis=1)
            logits = linear + inter
            probs = sigmoid(logits)
            grad_logits = (probs - yy).astype(np.float32)    # (b,)

            # Gradients
            grad_w = z.T @ grad_logits + L2 * w
            grad_w0 = np.float32(grad_logits.sum())
            # d_inter/dV = z.T @ A - (z^2).T @ V
            grad_V = z.T @ A - (z * z).T @ V + L2 * V

            t += 1
            # Adam update
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Build per-byte lookup tables
    lin_table = np.zeros((d_in, 256), np.float32)
    emb_table = np.zeros((d_in, 256, D_EMB), np.float32)
    emb_sq_table = np.zeros((d_in, 256, D_EMB), np.float32)

    for j in range(d_in):
        start = col_feat_start[j]
        E = enc[j]               # (256, feat_j)
        for v in range(256):
            z_vec = E[v]         # (feat_j,)
            if np.any(z_vec):
                idxs = slice(start, start + E.shape[1])
                lin_table[j, v] = np.dot(z_vec, w[idxs])
                emb_sum = z_vec @ V[idxs]            # (D_EMB,)
                emb_sq_sum = (z_vec * z_vec) @ (V[idxs] * V[idxs])
                emb_table[j, v] = emb_sum
                emb_sq_table[j, v] = emb_sq_sum

    # Write weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d_in, D_EMB, C)
    out = header
    out += struct.pack("<f", w0)
    out += lin_table.astype("<f4").tobytes()
    out += emb_table.astype("<f4").tobytes()
    out += emb_sq_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm family.
 * ./infer weights.bin in.rec N
 * Each input record is d_in bytes; output is one byte class (0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_in = hd[1], d_emb = hd[2], C = hd[3];
    if (C != 2 || d_in <= 0 || d_emb <= 0) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 20 + (size_t)d_in * 256 * (1 + 2 * d_emb) * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *lin_table = p; p += (size_t)d_in * 256;
    const float *emb_table = p; p += (size_t)d_in * 256 * d_emb;
    const float *emb_sq_table = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb_sum[16], emb_sq_sum[16];  // d_emb <= 16
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_in) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_in); return 3; }

        float linear = w0;
        for (int f = 0; f < d_emb; f++) { emb_sum[f] = 0.0f; emb_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d_in; j++) {
            unsigned char v = xi[j];
            size_t base = ((size_t)j * 256 + v);
            linear += lin_table[base];
            for (int f = 0; f < d_emb; f++) {
                float e = emb_table[base * d_emb + f];
                emb_sum[f] += e;
                emb_sq_sum[f] += emb_sq_table[base * d_emb + f];
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < d_emb; f++) {
            float s = emb_sum[f];
            inter += s * s - emb_sq_sum[f];
        }
        inter *= 0.5f;
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```