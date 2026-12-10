```hypothesis
We propose a factorization machine (FM) with binary features for each column–value pair. FM captures pairwise feature interactions via low-rank embeddings, which is effective for tabular data with categorical features. The adult dataset has 14 columns with mixed ordinal/categorical types, all encoded as 256 bins. A FM with embedding dimension 8 should improve over linear models by modeling interactions while remaining fast at inference (only 14×8 multiply–adds per item). If dev accuracy does not exceed label‑linear (0.8524) or inference cost exceeds label‑linear significantly, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed‑size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D4C31, d, k, C, w0, w[d*256], V[d*256*k] (all float32 little‑endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 30
K = 8                     # embedding dimension


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "binary classification only"

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # feature index for each column value: col * 256 + val
    idx = X.astype(np.int32) + (np.arange(d, dtype=np.int32) * 256)   # (n, d)

    D = d * 256
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    w = np.zeros(D, dtype=np.float32)
    V = (rng.normal(0, 0.01, size=(D, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s + BATCH]
            b = len(batch_idx)
            idx_b = idx[batch_idx]          # (b, d)
            y_b = y[batch_idx]              # (b,)

            # gather parameters for active features
            w_b = w[idx_b]                  # (b, d)
            V_b = V[idx_b]                  # (b, d, K)

            # linear part
            linear = w0 + w_b.sum(axis=1)   # (b,)

            # interaction part
            s_f = V_b.sum(axis=1)           # (b, K)
            V_sq_sum = (V_b ** 2).sum(axis=1)  # (b, K)
            interaction = 0.5 * ((s_f ** 2 - V_sq_sum).sum(axis=1))  # (b,)

            logit = linear + interaction
            # stable sigmoid gradient
            z = np.maximum(-logit, 0)
            log_exp = np.log1p(np.exp(-np.abs(logit))) + z
            prob = 1 / (1 + np.exp(-logit))
            grad_logit = prob - y_b          # (b,)

            # gradients
            g_w0 = grad_logit.mean()
            g_w = np.zeros_like(w)
            np.add.at(g_w, idx_b.ravel(), grad_logit.repeat(d))

            # for V: grad_V[i,f] = grad_logit * (s_f - V[i,f]) for active i
            g_V = np.zeros_like(V)
            # s_f per example: (b, K)
            # V_b: (b, d, K)
            diff = s_f[:, None, :] - V_b     # (b, d, K)
            grad_V_b = grad_logit[:, None, None] * diff   # (b, d, K)
            np.add.at(g_V, idx_b.ravel(), grad_V_b.reshape(-1, K))

            # L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # write weights.bin
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4I", magic, d, K, C)
    body = struct.pack("<f", w0) + w.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int D = d * 256;
    long expected = 16 + 4 + 4L * D * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 16);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        float s_f[32];   // K <= 32 (we use K=8)
        float V_sq_sum[32];
        for (int f = 0; f < K; f++) { s_f[f] = 0.0f; V_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            linear += w[idx];
            const float *v = V + (long)idx * K;
            for (int f = 0; f < K; f++) {
                float vf = v[f];
                s_f[f] += vf;
                V_sq_sum[f] += vf * vf;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            interaction += 0.5f * (s_f[f] * s_f[f] - V_sq_sum[f]);
        }

        float logit = linear + interaction;
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```