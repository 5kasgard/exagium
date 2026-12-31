```hypothesis
Family: label-fm (Factorization Machine). Adult income depends on feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. An FM with k=8 latent factors adds only O(d·k) parameters and O(d·k) inference cost, capturing all pairwise interactions via the efficient (∑v)²−∑v² trick. It should beat label-linear's 0.8524 dev accuracy while staying near its 719 Ir/item. Failure: dev accuracy ≤0.853 or Ir/item >1500.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Encodes ordinal z-scored, categorical one-hot.
FM: w0 + Σ w_i[x_i] + ½((Σ v_i[x_i])² - Σ v_i[x_i]²) with k=8 factors. Adam lr=1e-2, L2=1e-5, batch=256, epochs=30.
Weights: magic 0x464D3100, d, k, C; float32 w0, w[d][256], v[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-2, 1e-5, 256, 30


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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build encoders per column (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Flatten to one-hot style features for FM (each byte value gets its own weight & factor)
    # But FM operates on raw categorical indices; we'll use 256 categories per field directly.
    # So we have d fields, each with 256 possible values.
    n = X.shape[0]

    # Parameters: w0 (scalar), w[d, 256], v[d, 256, K]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # [B, d]
            yi = y[idx]          # [B]
            B = len(idx)

            # Forward: compute logits
            # linear: w0 + sum_j w[j, xi[:,j]]
            # interaction: 0.5 * ( (sum_j v[j, xi[:,j], :])^2 - sum_j v[j, xi[:,j], :]^2 ).sum(axis=1)
            linear = w0 + np.sum(w[np.arange(d), xi.T], axis=0)  # [B]
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v2 = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v_j = v[j, xi[:, j], :]      # [B, K]
                sum_v += v_j
                sum_v2 += v_j * v_j
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # [B]
            logits = linear + inter

            # Logistic loss gradient
            # p = 1 / (1 + exp(-logits)); grad = p - y (for y in {0,1})
            # But we need gradient w.r.t. logits for BCE: p - y
            p = 1.0 / (1.0 + np.exp(-logits))
            g = (p - yi).astype(np.float32)  # [B]

            # Gradients
            # dw0 = mean(g)
            # dw[j, val] = mean(g * indicator)
            # dv[j, val, k] = mean(g * (sum_v[k] - v[j,val,k]))
            dw0 = np.mean(g)
            dw = np.zeros_like(w)
            dv = np.zeros_like(v)
            for j in range(d):
                vals = xi[:, j]
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        g_mask = g[mask]
                        dw[j, val] = np.mean(g_mask)
                        # dv: g * (sum_v - v_j_val)
                        diff = sum_v[mask] - v[j, val, :]  # [count, K]
                        dv[j, val, :] = np.mean(g_mask[:, None] * diff, axis=0)

            # L2 regularization
            dw += L2 * w
            dv += L2 * v

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * dw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * dw0 * dw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * dw * dw
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            # v
            m_v = beta1 * m_v + (1 - beta1) * dv
            v_v = beta2 * v_v + (1 - beta2) * dv * dv
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + eps)

    # Write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per field). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x464D3100), d, k, C; float32 w0, w[d][256], v[d][256][k].
 * Logit = w0 + sum_j w[j][x_j] + 0.5*( (sum_j v[j][x_j])^2 - sum_j v[j][x_j]^2 ).
 * Class 1 if logit > 0 else 0. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;                           // [d][256]
    const float *v = p + 1 + (long)d * 256;           // [d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += w[(long)j * 256 + val];
            const float *vj = v + ((long)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vjk = vj[kk];
                sum_v[kk] += vjk;
                sum_v2[kk] += vjk * vjk;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sv = sum_v[kk];
            inter += 0.5f * (sv * sv - sum_v2[kk]);
        }
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```