```hypothesis
Family: label-fm (Factorization Machine). The Adult dataset has strong pairwise interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. FM models all pairwise interactions via low-rank embeddings (K=8), adding only d*256*K*C ≈ 57K params vs label-linear's 7K, with O(d*K*C) inference cost. It should beat label-linear's 0.8524 accuracy while staying well below label-mlp16's 2325 Ir/item. Failure: if dev accuracy ≤ 0.8524 or Ir/item > 1500.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Export: magic 0x464D0001, d, K, C; float32 LW[d][256][C], V[d][256][K][C], bias[C]."""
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

    # Init: linear weights (d, 256, C), embeddings (d, 256, K, C), bias (C,)
    LW = (rng.normal(0, 0.01, (d, 256, C)) * math.sqrt(2.0 / d)).astype(np.float32)
    V  = (rng.normal(0, 0.01, (d, 256, K, C)) * math.sqrt(2.0 / (d * K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [LW, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            b = xb.shape[0]

            # Forward
            linear = bias + np.sum(LW[np.arange(d)[:, None, None], xb.T, :], axis=0)  # (b, C)
            V_sum = np.sum(V[np.arange(d)[:, None, None], xb.T, :, :], axis=0)       # (b, K, C)
            V_sum2 = np.sum(V[np.arange(d)[:, None, None], xb.T, :, :]**2, axis=0)   # (b, K, C)
            inter = 0.5 * np.sum(V_sum**2 - V_sum2, axis=1)                          # (b, C)
            scores = linear + inter

            # Softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            P = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            P[np.arange(b), yb] -= 1.0
            dL_dscore = (P / b).astype(np.float32)  # (b, C)

            # Gradients
            dbias = dL_dscore.sum(axis=0)
            dLW = np.zeros_like(LW)
            dV = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]  # (b,)
                # Linear weights
                for c in range(C):
                    np.add.at(dLW[j, :, c], xj, dL_dscore[:, c])
                # Embeddings
                for k in range(K):
                    for c in range(C):
                        contrib = dL_dscore[:, c] * (V_sum[:, k, c] - V[j, xj, k, c])
                        np.add.at(dV[j, :, k, c], xj, contrib)

            # L2 regularization
            dLW += L2 * LW
            dV  += L2 * V

            grads = [dLW, dV, dbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += LW.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *LW = (const float *)(hd + 4);
    const float *V  = LW + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lw = LW + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lw[c];

            const float *vj = V + ((long)j * 256 + v) * K * C;
            for (int c = 0; c < C; c++) {
                const float *vc = vj + c;
                for (int kk = 0; kk < K; kk++, vc += C) {
                    float val = *vc;
                    sum_v[kk]  += val;
                    sum_v2[kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                inter += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v2[kk]);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```