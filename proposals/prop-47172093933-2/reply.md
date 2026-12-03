```hypothesis
Family: label-fm (Factorization Machine with shared embeddings and class-specific linear terms).
Why: Adult is tabular with mixed ordinal/categorical features; pairwise interactions matter and FM computes them in O(d·k) via the kernel trick (d=14, k=8 → ~112 ops). Shared embeddings keep weights small and inference fast.
Failure: Dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 719.
```

```python
"""label-fm: Factorization Machine (degree 2) with shared embeddings and per-class linear weights.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports binary: magic 0x464D4C31, d, k, C, then
w0[C], w[d][256][C], v[d][256][k] (all float32 little-endian)."""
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
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.zeros(C, np.float32)
    w = np.zeros((d, 256, C), np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    params = [w0, w, v]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            # Linear part: w0 + sum_i w[i, xb[:,i]]
            lin = w0 + np.sum(w[np.arange(d)[:, None, None], xb.T[:, :, None], np.arange(C)], axis=0)  # (B, C)
            # Interaction part (shared)
            # sum_v = sum_i v[i, xb[:,i]]  (B, K)
            sum_v = np.sum(v[np.arange(d)[:, None, None], xb.T[:, :, None], :], axis=0)  # (B, K)
            # sum_v_sq = sum_i v[i, xb[:,i]]^2
            sum_v_sq = np.sum(v[np.arange(d)[:, None, None], xb.T[:, :, None], :] ** 2, axis=0)  # (B, K)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)  # (B,)

            scores = lin + inter[:, None]  # (B, C)

            # Softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)  # (B, C)

            # Gradient w.r.t. w0
            gw0 = grad_scores.sum(axis=0)  # (C,)

            # Gradient w.r.t. w
            gw = np.zeros_like(w)
            for i in range(d):
                vals = xb[:, i]
                for c in range(C):
                    np.add.at(gw[i, :, c], vals, grad_scores[:, c])

            # Gradient w.r.t. v
            # dL/dv_i[v] = sum_{b: xb[b,i]==v} g_b * (sum_v[b] - v_i[v])
            # where g_b = sum_c grad_scores[b, c]
            g_sum = grad_scores.sum(axis=1)  # (B,)
            gv = np.zeros_like(v)
            for i in range(d):
                vals = xb[:, i]
                for k in range(K):
                    # sum_v[b, k] - v[i, vals[b], k]
                    diff = sum_v[:, k] - v[i, vals, k]
                    np.add.at(gv[i, :, k], vals, g_sum * diff)

            # L2 regularization gradients
            gw0 += L2 * w0
            gw += L2 * w
            gv += L2 * v

            grads = [gw0, gw, gv]
            t += 1
            for p, gr, (m, v_adam) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index (argmax).
 * Weights format: magic 0x464D4C31, int32 d, K, C; float32 w0[C], w[d][256][C], v[d][256][K]. */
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
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *v = w + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * K);
    float *sum_v_sq = (float *)malloc(sizeof(float) * K);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute shared interaction term
        for (int kk = 0; kk < K; kk++) {
            sum_v[kk] = 0.0f;
            sum_v_sq[kk] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *v_ptr = v + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v_ptr[kk];
                sum_v[kk] += val;
                sum_v_sq[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v_sq[kk];
        inter *= 0.5f;

        // Scores per class
        for (int c = 0; c < C; c++) scores[c] = w0[c] + inter;
        for (int j = 0; j < d; j++) {
            const float *w_ptr = w + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w_ptr[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```