```hypothesis
Factorization Machine (FM) with shared embeddings (k=8) captures pairwise feature interactions critical for Adult (e.g., education×occupation, marital-status×relationship) while keeping inference O(d·k) ≈ 112 FLOPs/item. Beats label-linear (0.8524) by modeling interactions linear models miss; matches label-mlp16 (0.8591) at lower cost. Failure: if interactions don't improve over linear or overfit on 26k samples.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via shared embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy. Exports: magic 0x464D3130, d, k, C; float32 W[d,256,C], V[d,256,k], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, K = 1, 0.01, 1e-4, 256, 30, 8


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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He init for embeddings, small for linear
    W = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [W, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            Wb = W[xb]                    # (bsz, d, C)
            Vb = V[xb]                    # (bsz, d, K)
            linear = Wb.sum(axis=1)       # (bsz, C)
            sumV = Vb.sum(axis=1)         # (bsz, K)
            sumV2 = (Vb * Vb).sum(axis=1) # (bsz, K)
            inter = 0.5 * ((sumV * sumV - sumV2).sum(axis=1))  # (bsz,)
            scores = linear + inter[:, None] + bias  # (bsz, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = probs / bsz  # (bsz, C)

            # Gradients
            g_bias = grad_scores.sum(axis=0)  # (C,)
            g_W = np.zeros_like(W)
            g_V = np.zeros_like(V)
            g_inter = grad_scores.sum(axis=1)  # (bsz,)

            # Accumulate per-feature gradients (d=14 small, loop is fine)
            for j in range(d):
                vj = xb[:, j]  # (bsz,)
                # Linear gradient: each active (j, vj[i]) gets grad_scores[i, :]
                for c in range(C):
                    np.add.at(g_W[j, :, c], vj, grad_scores[:, c])
                # FM gradient: dL/dV[j,v,f] = g_inter[i] * (sumV[i,f] - Vb[i,j,f])
                for f in range(K):
                    tmp = g_inter * (sumV[:, f] - Vb[:, j, f])  # (bsz,)
                    np.add.at(g_V[j, :, f], vj, tmp)

            # L2 regularization
            g_W += L2 * W
            g_V += L2 * V

            grads = [g_W, g_V, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t exp = 16 + 4UL * ((size_t)d * 256 * C + (size_t)d * 256 * K + C);
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (size_t)d * 256 * C;
    const float *bias = V + (size_t)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = malloc(sizeof(float) * K);
    float *sumV2 = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = W + ((size_t)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // FM interaction (shared across classes)
        for (int f = 0; f < K; f++) { sumV[f] = 0.0f; sumV2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((size_t)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float val = v[f];
                sumV[f] += val;
                sumV2[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (sumV[f] * sumV[f] - sumV2[f]);
        for (int c = 0; c < C; c++) scores[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```