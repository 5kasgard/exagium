```hypothesis
Factorization Machine (FM) with rank-8 embeddings captures pairwise feature interactions
efficiently, which is crucial for tabular data like Adult where feature combinations
(e.g., education × occupation) strongly predict income. It adds only ~32k parameters
over linear (14 features × 256 values × 9 floats) so inference stays fast. If dev accuracy
does not exceed label-linear's 0.8524 by at least 0.5pp, the interaction modelling is
insufficient for this dataset.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Each of 14 byte features gets a linear weight and
an 8-dim embedding per value (0-255). Logistic loss, Adam lr=1e-2, L2=1e-5, batch=64,
epochs=min(100, ceil(600000/n)). Weights: magic 0x464D0001, d, k, C; float32 w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # parameters: w[d, 256], V[d, 256, K]
    w = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            linear = np.zeros(bsz, np.float32)
            sumV = np.zeros((bsz, K), np.float32)
            sumV2 = np.zeros((bsz, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                linear += w[j, v]
                Vj = V[j, v]          # (bsz, K)
                sumV += Vj
                sumV2 += Vj * Vj
            inter = 0.5 * np.sum(sumV * sumV - sumV2, axis=1)
            logits = linear + inter

            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (bsz,)

            # gradients
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for j in range(d):
                v = xb[:, j]
                gw[j, v] += grad
                Vj = V[j, v]
                # d inter / d Vj = sumV - Vj
                gV[j, v] += grad[:, None] * (sumV - Vj)
            gw /= bsz
            gV /= bsz
            gw += L2 * w
            gV += L2 * V

            t += 1
            # Adam update
            for param, m, v, grad in [(w, mw, vw, gw), (V, mV, vV, gV)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per feature). Output: one byte class (0/1). */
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
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sumV[8], sumV2[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = 0.0f;
        for (int f = 0; f < K; f++) { sumV[f] = 0.0f; sumV2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear += w[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vj[f];
                sumV[f] += val;
                sumV2[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sumV[f] * sumV[f] - sumV2[f];
        inter *= 0.5f;

        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```