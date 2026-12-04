```hypothesis
Family: label-fm (factorization machine with rank-2 embeddings per feature-value).
Why: The adult dataset has 14 byte-valued features with rich pairwise interactions (e.g., education × occupation). A rank-2 FM captures these with only ~43 KB weights and O(d·R) inference (d=14, R=2), far cheaper than an MLP. It should beat the linear baseline (0.8524) and approach the MLP (0.8591) at lower CPU cost.
Failure: If dev accuracy ≤ 0.8524 or instructions/item exceed label-linear by >20%, the FM is not justified.
```

```python
"""Factorization Machine family for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3100, d, R, C; float32 bias[C], w[C][d][256], v[C][d][256][R]."""
import json, math, struct, sys

import numpy as np

R = 2                     # embedding rank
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters per class: bias, w[d][256], v[d][256][R]
    bias = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    v = (rng.normal(0, 0.01, (C, d, 256, R)) * math.sqrt(2.0 / R)).astype(np.float32)

    # Adam state
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    mv, vv = np.zeros_like(v), np.zeros_like(v)
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        scores = np.zeros((B, C), np.float32)
        for c in range(C):
            s = bias[c] + np.sum(w[c, np.arange(d), Xb.T], axis=0)  # (B,)
            # FM interaction: 0.5 * sum_r ( (sum_i v_{cir})^2 - sum_i v_{cir}^2 )
            sum_v = np.zeros((B, R), np.float32)
            sum_sq = np.zeros((B, R), np.float32)
            for i in range(d):
                vi = v[c, i, Xb[:, i]]      # (B, R)
                sum_v += vi
                sum_sq += vi * vi
            inter = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
            scores[:, c] = s + inter
        return scores

    def backward(Xb, grad_scores):
        # grad_scores: (B, C)
        B = Xb.shape[0]
        g_bias = np.zeros(C, np.float32)
        g_w = np.zeros((C, d, 256), np.float32)
        g_v = np.zeros((C, d, 256, R), np.float32)
        for c in range(C):
            g = grad_scores[:, c]                     # (B,)
            g_bias[c] = g.sum()
            # linear weights
            for i in range(d):
                np.add.at(g_w[c, i], Xb[:, i], g)
            # embeddings
            sum_v = np.zeros((B, R), np.float32)
            for i in range(d):
                sum_v += v[c, i, Xb[:, i]]
            for i in range(d):
                vi = v[c, i, Xb[:, i]]                # (B, R)
                # d inter / d v_{cir} = g * (sum_v_r - v_{cir})
                gv = g[:, None] * (sum_v - vi)        # (B, R)
                np.add.at(g_v[c, i], Xb[:, i], gv)
        return g_bias, g_w, g_v

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            scores = forward(Xb)
            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_scores = probs / len(yb)
            g_bias, g_w, g_v = backward(Xb, grad_scores)
            # L2 regularization on w and v
            g_w += L2 * w
            g_v += L2 * v
            t += 1
            # Adam updates
            for param, grad, m, v_adam in [
                (bias, g_bias, mb, vb),
                (w, g_w, mw, vw),
                (v, g_v, mv, vv),
            ]:
                m *= 0.9; m += 0.1 * grad
                v_adam *= 0.999; v_adam += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, R, C, then per-class bias, w, v
    magic = 0x464D3100
    header = struct.pack("<4i", magic, d, R, C)
    body = bytearray()
    for c in range(C):
        body += struct.pack("<f", bias[c])
        body += w[c].astype("<f4").tobytes()
        body += v[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm family.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d <= 0 || R <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t per_class = 1 + (size_t)d * 256 * (1 + R);
    size_t total_floats = (size_t)C * per_class;
    if (nw != 16 + (long)(total_floats * 4)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *params = (const float *)(hd + 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *sum_v = malloc(R * sizeof(float));
    float *sum_sq = malloc(R * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            const float *pc = params + c * per_class;
            float bias = pc[0];
            const float *w = pc + 1;
            const float *v = w + (size_t)d * 256;
            float s = bias;
            for (int j = 0; j < d; j++) s += w[j * 256 + xi[j]];
            for (int r = 0; r < R; r++) { sum_v[r] = 0.0f; sum_sq[r] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *vj = v + ((size_t)j * 256 + xi[j]) * R;
                for (int r = 0; r < R; r++) {
                    float val = vj[r];
                    sum_v[r] += val;
                    sum_sq[r] += val * val;
                }
            }
            float inter = 0.0f;
            for (int r = 0; r < R; r++) inter += sum_v[r] * sum_v[r] - sum_sq[r];
            scores[c] = s + 0.5f * inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```