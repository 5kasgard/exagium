```hypothesis
Factorization Machine (FM) with low-rank embeddings captures pairwise feature interactions crucial for tabular data like Adult, where combinations of categorical features (e.g., education×occupation) are predictive. A rank-4 FM adds only ~14k parameters (vs label-linear's ~3.6k) and computes 91 dot products of length 4 per item, staying fast. If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds 2× label-linear, the hypothesis fails.
```
```python
"""Factorization Machine (rank-4) for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
All 14 features treated as 256-category categorical. Model: bias + linear[feat][val] + sum_{i<j} <emb[i][val_i], emb[j][val_j]>.
Adam lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Exports: magic 0x464D4C31, d, k, C; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Parameters: bias (1), linear (d*256), emb (d*256*K)
    bias = np.array([0.0], dtype=np.float32)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    params = [bias, linear, emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = xb.shape[0]

            # Forward: logit = bias + linear + pairwise
            logit = np.full(m, bias[0], dtype=np.float32)
            for j in range(d):
                logit += linear[j, xb[:, j]]
            # pairwise interactions
            for i in range(d):
                ei = emb[i, xb[:, i]]          # (m, K)
                for j in range(i + 1, d):
                    ej = emb[j, xb[:, j]]
                    logit += np.sum(ei * ej, axis=1)

            # Binary cross-entropy gradient: sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32) / m

            # Gradients
            g_bias = np.array([grad_logit.sum()], dtype=np.float32)
            g_linear = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)

            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if mask.any():
                        g_linear[j, v] = grad_logit[mask].sum()
            for i in range(d):
                ei = emb[i, xb[:, i]]
                for j in range(i + 1, d):
                    ej = emb[j, xb[:, j]]
                    g = grad_logit[:, None] * ej
                    np.add.at(g_emb[i], xb[:, i], g)
                    g = grad_logit[:, None] * ei
                    np.add.at(g_emb[j], xb[:, j], g)

            # L2 regularization (skip bias)
            g_linear += L2 * linear
            g_emb += L2 * emb

            grads = [g_bias, g_linear, g_emb]
            t += 1
            for p, gr, (m_arr, v_arr) in zip(params, grads, state):
                m_arr *= 0.9; m_arr += 0.1 * gr
                v_arr *= 0.999; v_arr += 0.001 * gr * gr
                m_hat = m_arr / (1 - 0.9 ** t)
                v_hat = v_arr / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; then bias, linear, emb (all float32 little-endian)
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (rank-K) inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        for (int j = 0; j < d; j++) logit += linear[j * 256 + xi[j]];

        for (int ii = 0; ii < d; ii++) {
            const float *ei = emb + ((long)ii * 256 + xi[ii]) * K;
            for (int jj = ii + 1; jj < d; jj++) {
                const float *ej = emb + ((long)jj * 256 + xi[jj]) * K;
                float sum = 0.0f;
                for (int f = 0; f < K; f++) sum += ei[f] * ej[f];
                logit += sum;
            }
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```