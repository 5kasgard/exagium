```hypothesis
Family: label-fm (Factorization Machine on raw 14-byte features).
Why: The linear model ignores pairwise feature interactions. A Field-aware FM with per-class factor vectors (k=4) captures 2nd-order interactions between the 14 pre-binned fields (6 ordinal quantile bins, 8 categorical) at ~800 multiply-adds/item — only ~1.1× label-linear's cost. On this tabular task with known feature interactions (e.g., education×occupation, marital×sex), FMs typically close 30–50% of the gap to GBDTs.
Failure signal: If dev accuracy ≤ 0.853 (≤ label-linear + 0.001) or Ir/item > 1000, the factor dimension or optimization is insufficient.
```

```python
"""label-fm: Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights: magic 0x464D3130, d, k, C; float32 W[C][d][256], V[C][d][256][k], b[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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

    # He-ish init for linear, smaller for factors
    W = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = len(X)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yi = X[idx], y[idx]
            m = len(yi)

            # Scores: (m, C)
            linear = b + np.sum(W[:, xi.T, np.arange(d)], axis=2).T  # (m, C)
            inter = np.zeros((m, C), np.float32)
            for c in range(C):
                # sum_{i<j} <V[c,i,xi], V[c,j,xj]>
                acc = np.zeros((m, K), np.float32)
                for i in range(d):
                    vi = V[c, i, xi[:, i]]          # (m, K)
                    inter[c] += np.sum(acc * vi, axis=1)
                    acc += vi
            scores = linear + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yi] -= 1.0
            grad_scores = (probs / m).astype(np.float32)   # (m, C)

            # Gradients
            grad_b = grad_scores.sum(axis=0)                # (C,)
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)

            for c in range(C):
                g = grad_scores[:, c]                       # (m,)
                # dL/dW[c,i,v] = sum_{examples with xi==v} g
                for i in range(d):
                    np.add.at(grad_W[c, i], xi[:, i], g)
                # dL/dV[c,i,v,f] = sum_{examples with xi==v} g * sum_{j!=i} V[c,j,xj,f]
                for i in range(d):
                    # sum_{j!=i} V[c,j,xj] for each example
                    sum_others = np.zeros((m, K), np.float32)
                    for j in range(d):
                        if j != i:
                            sum_others += V[c, j, xi[:, j]]
                    vi_vals = xi[:, i]
                    for f in range(K):
                        np.add.at(grad_V[c, i, :, f], vi_vals, g * sum_others[:, f])

            grads = [grad_W, grad_V, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                m_hat = m1 / (1 - 0.9 ** t)
                v_hat = v1 / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # Pack weights: magic, d, K, C; then W[C][d][256], V[C][d][256][K], b[C]
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class (argmax).
 * Weights: magic 0x464D3130, int32 d, K, C; float32 W[C][d][256], V[C][d][256][K], b[C]. */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + (size_t)C * d * 256 * 4                 /* W */
        + (size_t)C * d * 256 * K * 4             /* V */
        + (size_t)C * 4;                          /* b */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (size_t)C * d * 256;
    const float *b = V + (size_t)C * d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *acc = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        /* Linear term */
        for (int c = 0; c < C; c++) {
            const float *Wc = W + (size_t)c * d * 256;
            for (int j = 0; j < d; j++) scores[c] += Wc[j * 256 + xi[j]];
        }

        /* Interaction term per class */
        for (int c = 0; c < C; c++) {
            const float *Vc = V + (size_t)c * d * 256 * K;
            /* acc[f] = sum_{j<current} Vc[j][xj][f] */
            for (int f = 0; f < K; f++) acc[f] = 0.0f;
            for (int j = 0; j < d; j++) {
                const float *vj = Vc + (size_t)j * 256 * K + (size_t)xi[j] * K;
                for (int f = 0; f < K; f++) scores[c] += acc[f] * vj[f];
                for (int f = 0; f < K; f++) acc[f] += vj[f];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```