```hypothesis
Factorization Machine (FM) with k=8 latent factors treats all 14 columns as 256-ary categorical features (ordinals are pre-binned). It adds pairwise interactions via the FM trick: score = w·x + 0.5*∑_f((∑_j V_jf)² - ∑_j V_jf²), computed in O(d·k) time. This captures critical interactions (e.g., education×occupation, capital-gain×hours) that linear models miss, while staying near label-linear's inference cost. Failure: dev accuracy ≤0.8524 or Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C=1; float32 w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # w: [d, 256], V: [d, 256, K]
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(idx)

            # Forward: linear part
            lin = np.sum(w[np.arange(d), xb.T], axis=0)  # [B]
            # Forward: FM interaction part
            # sum_V[f] = sum_j V[j, x_j, f]
            sum_V = np.zeros((B, K), dtype=np.float32)
            sum_V_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vj = V[j, xb[:, j]]      # [B, K]
                sum_V += vj
                sum_V_sq += vj * vj
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)  # [B]

            score = lin + inter
            p = sigmoid(score)
            # Gradient of log loss: p - y
            grad = (p - yb).astype(np.float32)  # [B]

            # Backward: linear weights
            # dw[j, v] += sum_{i: x_i[j]=v} grad_i
            g_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(g_w[j], xb[:, j], grad)

            # Backward: V
            # d(inter)/dV[j,v,f] = sum_V[f] - V[j,v,f]  (for each sample where x_j=v)
            g_V = np.zeros_like(V)
            for j in range(d):
                vj = V[j, xb[:, j]]              # [B, K]
                # coeff = sum_V - vj  [B, K]
                coeff = sum_V - vj
                # grad contribution = grad_i * coeff_i
                g_contrib = grad[:, None] * coeff  # [B, K]
                np.add.at(g_V[j], xb[:, j], g_contrib)

            # L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            t += 1
            # Adam update
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            mw = beta1 * mw + (1 - beta1) * g_w
            mV = beta1 * mV + (1 - beta1) * g_V
            vw = beta2 * vw + (1 - beta2) * (g_w * g_w)
            vV = beta2 * vV + (1 - beta2) * (g_V * g_V)
            mw_hat = mw / (1 - beta1 ** t)
            mV_hat = mV / (1 - beta1 ** t)
            vw_hat = vw / (1 - beta2 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            w -= LR * mw_hat / (np.sqrt(vw_hat) + eps)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)

    # Pack weights: magic, d, K, C=1, then w[d][256], V[d][256][K]
    out = struct.pack("<4i", 0x464D3130, d, K, 1)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class (0 or 1). */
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
    if (C != 1 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = 0.0f;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += w[(long)j * 256 + v];
            const float *vj = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float vjf = vj[f];
                sum_V[f] += vjf;
                sum_V_sq[f] += vjf * vjf;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_V[f] * sum_V[f] - sum_V_sq[f];
        inter *= 0.5f;
        float score = lin + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```