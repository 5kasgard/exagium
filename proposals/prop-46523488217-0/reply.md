```hypothesis
Factorization Machine (FM) with rank-8 shared interaction vectors and per-class linear terms.
Captures pairwise feature interactions (critical for Adult: education×occupation, marital×sex, etc.)
with O(d·K) inference cost (d=14, K=8 → ~900 mul-adds/item), far lighter than MLP.
Should beat label-linear's 0.8524; if dev accuracy ≤0.853, interactions don't help this task.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Learns per-class bias/linear weights + shared
rank-K interaction vectors per feature value. Exports: magic 0x464D31, d, K, C; float32 w0[C], w[C][d][256], V[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 100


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

    # params: w0[C], w[C][d][256], V[d][256][K]
    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: scores[c] = w0[c] + sum_j w[c,j,xj] + sum_{j1<j2} sum_k V[j1,xj1,k]*V[j2,xj2,k]
            scores = w0.astype(np.float32).copy()
            scores += w[:, np.arange(d), xb.T].sum(axis=2).T  # (bsz, C)

            # pairwise interactions via (sum V)^2 - sum V^2 trick
            # sum_k (sum_j V[j,xj,k])^2 = sum_k sum_j V^2 + 2 sum_{j1<j2} V[j1]V[j2]
            V_sum = V[np.arange(d), xb.T].sum(axis=1)  # (bsz, K)
            V_sq_sum = (V[np.arange(d), xb.T] ** 2).sum(axis=1)  # (bsz, K)
            inter = 0.5 * ((V_sum ** 2 - V_sq_sum).sum(axis=1))  # (bsz,)
            scores += inter[:, None]  # broadcast to C classes

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # (bsz, C)

            # gradients
            gw0 = probs.sum(axis=0)  # (C,)
            gw = np.zeros_like(w)
            for c in range(C):
                gw[c] += (probs[:, c:c+1] * (xb[:, :, None] == np.arange(256))).sum(axis=0).T  # (d, 256) -- too slow

            # Efficient gradient for w: for each feature j, accumulate probs[c] for each value v
            gw = np.zeros_like(w)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(gw[c, j], vals, probs[:, c])

            # gradient for V: dL/dV[j,v,k] = sum_i prob_i * (V_sum[i,k] - V[j,v,k]) * 1{x_ij=v}
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                for k in range(K):
                    # V_sum[:,k] - V[j,vals,k]  shape (bsz,)
                    diff = V_sum[:, k] - V[j, vals, k]
                    for c in range(C):
                        np.add.at(gV[j, :, k], vals, probs[:, c] * diff)

            # L2 regularization
            gw0 += L2 * w0
            gw += L2 * w
            gV += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # export
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax).
 * Weights: magic 0x464D31, int32 d, K, C; float32 w0[C], w[C][d][256], V[d][256][K]. */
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
    if (C < 1 || C > 256 || d < 1 || d > 256 || K < 1 || K > 256) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += (long)C * d * 256;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Vsum = malloc(sizeof(float) * K);
    float *Vsqsum = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = w0[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) scores[c] += w[((long)c * d + j) * 256 + v];
        }

        for (int kk = 0; kk < K; kk++) { Vsum[kk] = 0.0f; Vsqsum[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = Vjv[kk];
                Vsum[kk] += val;
                Vsqsum[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += Vsum[kk] * Vsum[kk] - Vsqsum[kk];
        inter *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```