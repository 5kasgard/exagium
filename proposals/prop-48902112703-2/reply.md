```hypothesis
Family: label-fm (Factorization Machine for tabular label tasks).
Why: Adult income depends on feature interactions (e.g., education × occupation, marital-status × relationship) that linear models miss. FM captures all pairwise interactions via low-rank embeddings (k=8) with only ~65k parameters — far fewer than MLP or GBDT — while adding minimal inference overhead vs label-linear. The per-byte embedding tables exploit the task's native 255-bin encoding directly, no preprocessing needed.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 1500 (2× label-linear), the hypothesis fails.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: int32 magic 0x464D31, d, k, C; float32 bias[C], linear[C][d][256], emb[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Xavier init for embeddings and linear weights
    scale_emb = math.sqrt(6.0 / (256 + K))
    scale_lin = math.sqrt(6.0 / (256 + C))
    bias = np.zeros(C, np.float32)
    linear = (rng.uniform(-1, 1, (C, d, 256)) * scale_lin).astype(np.float32)
    emb = (rng.uniform(-1, 1, (C, d, 256, K)) * scale_emb).astype(np.float32)

    params = [bias, linear, emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward: compute scores for both classes
            scores = np.zeros((m, C), np.float32)
            for c in range(C):
                scores[:, c] = bias[c]
                # Linear part
                for j in range(d):
                    scores[:, c] += linear[c, j, xb[:, j]]
                # FM interaction part: 0.5 * sum_k ( (sum_i v_ik)^2 - sum_i v_ik^2 )
                sum_v = np.zeros((m, K), np.float32)
                sum_v2 = np.zeros((m, K), np.float32)
                for j in range(d):
                    v = emb[c, j, xb[:, j]]  # (m, K)
                    sum_v += v
                    sum_v2 += v * v
                inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
                scores[:, c] += inter

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grads_out = (probs / m).astype(np.float32)  # (m, C)

            # Gradients
            g_bias = np.zeros(C, np.float32)
            g_linear = np.zeros((C, d, 256), np.float32)
            g_emb = np.zeros((C, d, 256, K), np.float32)

            for c in range(C):
                gc = grads_out[:, c]  # (m,)
                g_bias[c] = gc.sum() + L2 * bias[c]
                for j in range(d):
                    xj = xb[:, j]
                    # Linear gradient
                    for val in range(256):
                        mask = (xj == val)
                        if mask.any():
                            g_linear[c, j, val] = gc[mask].sum() + L2 * linear[c, j, val]
                    # Embedding gradient
                    v = emb[c, j, xj]  # (m, K)
                    sum_v_c = np.zeros(K, np.float32)
                    for u in range(K):
                        sum_v_c[u] = v[:, u].sum()
                    for val in range(256):
                        mask = (xj == val)
                        if mask.any():
                            gv = gc[mask, None] * (sum_v_c - v[mask])  # (|mask|, K)
                            g_emb[c, j, val] = gv.sum(axis=0) + L2 * emb[c, j, val]

            grads = [g_bias, g_linear, g_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, k, C, bias[C], linear[C][d][256], emb[C][d][256][k]
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float sc = bias[c];
            /* linear part */
            for (int j = 0; j < d; j++) sc += linear[((long)c * d + j) * 256 + xi[j]];
            /* FM interaction part */
            memset(sum_v, 0, sizeof(float) * K);
            memset(sum_v2, 0, sizeof(float) * K);
            for (int j = 0; j < d; j++) {
                const float *v = emb + (((long)c * d + j) * 256 + xi[j]) * K;
                for (int u = 0; u < K; u++) {
                    float val = v[u];
                    sum_v[u] += val;
                    sum_v2[u] += val * val;
                }
            }
            for (int u = 0; u < K; u++) sc += 0.5f * (sum_v[u] * sum_v[u] - sum_v2[u]);
            scores[c] = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```