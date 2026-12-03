```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings, k=2).
Why: Adult has 14 columns (6 ordinal quantized to 255 bins, 8 categorical). A linear model ignores feature interactions; a full FM captures pairwise interactions with O(d*k) inference cost (d=14, k=2). Per-class embeddings keep the interaction term class-specific. This should beat label-linear (0.8524) while staying far faster than label-gbdt/label-knn.
Failure signal: dev accuracy ≤ 0.8524 or instructions/item > 2000.
```

```python
"""Factorization Machine (k=2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x464D3132, int32 d, k, C; float32 L[d][256][C], E[d][256][k][C], b[C]."""
import json, math, struct, sys

import numpy as np

K = 2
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: linear L[d,256,C], embeddings E[d,256,K,C], bias b[C]
    L = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    E = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [L, E, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]           # (B, d)
            yy = y[idx]           # (B,)

            # Forward
            linear = b + np.sum(L[np.arange(d)[:, None], xi.T], axis=0)   # (B, C)
            v = np.sum(E[np.arange(d)[:, None], xi.T], axis=0)            # (B, K, C)
            v_sq = np.sum(v * v, axis=1)                                  # (B, C)
            e_sq = np.sum(E[np.arange(d)[:, None], xi.T] ** 2, axis=(1,2))# (B, C)
            inter = 0.5 * (v_sq - e_sq)                                   # (B, C)
            scores = linear + inter                                       # (B, C)

            # Softmax gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = probs / len(yy)                                 # (B, C)

            # Gradients
            g_b = grad_scores.sum(axis=0)                                 # (C,)
            g_L = np.zeros_like(L)
            g_E = np.zeros_like(E)

            # Vectorized accumulation over batch
            for j in range(d):
                vals = xi[:, j]                                           # (B,)
                g_L[j, vals] += grad_scores                               # (B, C) -> (256, C) via scatter-add
                # g_E[j, vals, :, :] += grad_scores[:, None, :] * v[:, :, :]? Need per-example v.
                # Instead, loop over batch for embeddings (d=14, B=64 small)
            # Simpler: loop over batch for embedding grads
            for b_idx in range(len(yy)):
                g = grad_scores[b_idx]                                    # (C,)
                v_b = v[b_idx]                                            # (K, C)
                for j in range(d):
                    val = xi[b_idx, j]
                    g_L[j, val] += g
                    e_b = E[j, val]                                       # (K, C)
                    # d_inter/d_e = v - e
                    g_E[j, val] += g * (v_b - e_b)

            # L2 on L and E
            g_L += L2 * L
            g_E += L2 * E

            grads = [g_L, g_E, g_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x464D3132, d, K, C)
    out += L.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (k=2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per column). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (K != 2 || C != 2 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *L = (const float *)(hd + 4);
    const float *E = L + (long)d * 256 * C;
    const float *b = E + (long)d * 256 * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2] = {b[0], b[1]};
        float v[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        float e_sq[2] = {0.0f, 0.0f};

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            long baseL = ((long)j * 256 + val) * C;
            long baseE = ((long)j * 256 + val) * K * C;
            for (int c = 0; c < C; c++) {
                score[c] += L[baseL + c];
                float e0 = E[baseE + c];
                float e1 = E[baseE + 2 + c];
                v[c][0] += e0;
                v[c][1] += e1;
                e_sq[c] += e0 * e0 + e1 * e1;
            }
        }

        for (int c = 0; c < C; c++) {
            float v_sq = v[c][0] * v[c][0] + v[c][1] * v[c][1];
            score[c] += 0.5f * (v_sq - e_sq[c]);
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```