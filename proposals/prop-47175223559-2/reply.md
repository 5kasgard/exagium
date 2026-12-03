```hypothesis
Factorization Machines capture pairwise feature interactions via low-rank latent vectors, which are crucial for tabular data like Adult where feature combinations (e.g., education × occupation) strongly predict income. With k=4, the model adds only ~4× parameters over linear but computes interactions in O(d·k) time per example. If dev accuracy ≤ 0.8524 or Ir/item > 719, the approach fails to improve on label-linear.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Each feature (0..d-1) has 256 values; we learn linear weight w[j][v] and
latent vector V[j][v][f] for f in 0..k-1 (k=4). Logit = sum_j w[j][x_j] + sum_f 0.5*((sum_j V[j][x_j][f])^2 - sum_j V[j][x_j][f]^2).
Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Weights: magic 0x464D3100, d, k, C; float32 w[d][256], V[d][256][k]."""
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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    # parameters
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # forward
            linear = np.zeros(bsz, dtype=np.float32)
            sumV = np.zeros((bsz, K), dtype=np.float32)
            sumV2 = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                linear += w[j, vals]
                sumV += V[j, vals, :]
                sumV2 += V[j, vals, :] ** 2
            inter = 0.5 * np.sum(sumV * sumV - sumV2, axis=1)
            logit = linear + inter
            # sigmoid
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)  # dL/dlogit

            # gradients
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                # linear part
                np.add.at(gw[j], vals, grad)
                # interaction part
                for f in range(K):
                    # d(inter)/dV[j,v,f] = (sumV[:,f] - V[j,vals,f]) for each sample where x_j=v
                    tmp = (sumV[:, f] - V[j, vals, f]) * grad
                    np.add.at(gV[j, :, f], vals, tmp)

            # L2 regularization
            gw += L2 * w
            gV += L2 * V

            t += 1
            # Adam update
            mw = beta1 * mw + (1 - beta1) * gw
            mV = beta1 * mV + (1 - beta1) * gV
            vw = beta2 * vw + (1 - beta2) * (gw * gw)
            vV = beta2 * vV + (1 - beta2) * (gV * gV)
            mw_hat = mw / (1 - beta1 ** t)
            mV_hat = mV / (1 - beta1 ** t)
            vw_hat = vw / (1 - beta2 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            w -= LR * mw_hat / (np.sqrt(vw_hat) + eps)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)

    # write weights
    magic = 0x464D3100  # "FM1\0"
    out = struct.pack("<4i", magic, d, K, C)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0 or 1). */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = 0.0f;
        float sumV[16];  // K <= 16
        float sumV2[16];
        for (int f = 0; f < K; f++) { sumV[f] = 0.0f; sumV2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += w[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vj[f];
                sumV[f] += val;
                sumV2[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (sumV[f] * sumV[f] - sumV2[f]);
        float logit = linear + inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```