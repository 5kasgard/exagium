```hypothesis
Family: label-fm (Factorization Machine with low-rank interactions).
Why: The adult task has 14 mixed-type columns; a linear model (label-linear) ignores feature interactions. A second-order FM adds pairwise interactions via shared low-rank embeddings (K=4), capturing combinatorial effects (e.g., education × occupation) with only ~35k parameters. It stays in the "table lookup" regime for fast inference and should exceed label-linear's 0.8524 accuracy while remaining far cheaper than label-gbdt.
Failure signal: Dev accuracy ≤ 0.8524 or inference cost > 2× label-linear.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, K, C; float32 L[d][256][C], V[d][256][K], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters: L[d][256][C], V[d][256][K], bias[C]
    L = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [L, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = xb.shape[0]

            # forward
            lin = bias + np.sum(L[np.arange(d)[:, None], xb.T, :], axis=0)  # (m, C)
            v_sum = np.sum(V[np.arange(d)[:, None], xb.T, :], axis=0)        # (m, K)
            v_sq_sum = np.sum(V[np.arange(d)[:, None], xb.T, :] ** 2, axis=0)  # (m, K)
            inter = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1, keepdims=True)  # (m, 1)
            logits = lin + inter  # (m, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_logits = (probs / m).astype(np.float32)  # (m, C)

            # gradients
            g_bias = grad_logits.sum(axis=0)
            g_L = np.zeros_like(L)
            g_V = np.zeros_like(V)

            # scatter-add for L and V
            for j in range(d):
                vals = xb[:, j]
                # L gradient
                np.add.at(g_L[j], vals, grad_logits)
                # V gradient: dI/dV_j = (v_sum - V_j) * grad_logits.sum(axis=1, keepdims=True)
                # Actually interaction is added equally to all classes, so factor = grad_logits.sum(axis=1)
                factor = grad_logits.sum(axis=1)  # (m,)
                # v_sum_per_sample = v_sum  (m, K)
                # V_j_vals = V[j, vals, :]  (m, K)
                # g_V[j, vals, :] += (v_sum - V_j_vals) * factor[:, None]
                diff = v_sum - V[j, vals, :]
                np.add.at(g_V[j], vals, diff * factor[:, None])

            # L2 regularization
            g_L += L2 * L
            g_V += L2 * V

            grads = [g_L, g_V, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                p -= LR * (m1 / (1 - 0.9 ** t)) / (np.sqrt(v1 / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += L.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *L = p; p += (long)d * 256 * C;
    const float *V = p; p += (long)d * 256 * K;
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * K);
    float *v_sq_sum = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int kk = 0; kk < K; kk++) { v_sum[kk] = 0.0f; v_sq_sum[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Lj = L + ((long)j * 256 + v) * C;
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int c = 0; c < C; c++) logits[c] += Lj[c];
            for (int kk = 0; kk < K; kk++) {
                float val = Vj[kk];
                v_sum[kk] += val;
                v_sq_sum[kk] += val * val;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += v_sum[kk] * v_sum[kk] - v_sq_sum[kk];
        inter *= 0.5f;
        for (int c = 0; c < C; c++) logits[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```