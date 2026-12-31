```hypothesis
Family: label-fm (Factorization Machine for tabular data). Adult income has known pairwise interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. A field-aware FM with 14 fields, 256 values/field, and embedding dim K=4 adds only ~18K params, trains in seconds, and infers in ~364 multiply-adds/item. It should beat label-linear (0.8524) by >0.005 accuracy while staying under 2000 Ir/item. If dev accuracy ≤0.857 or Ir/item >2500, the model does not justify its complexity.
```
```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Field-aware FM: 14 fields, 256 values each, K=4.
Linear weights per field-value + K-dim embeddings per field-value. Binary logistic loss, Adam.
Exported: magic 0x464D5442, d, K, C=2, w0, w[d*256], V[d*256*K] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Params
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]
            yi = y[idx]
            bsz = len(yi)

            # Forward
            lin = w0 + np.sum(w[np.arange(d), xi.T], axis=0)
            fm = np.zeros(bsz, dtype=np.float32)
            for i, j in pairs:
                vi = V[i, xi[:, i]]
                vj = V[j, xi[:, j]]
                fm += np.sum(vi * vj, axis=1)

            logit = lin + fm
            p = sigmoid(logit)
            grad = (p - yi).astype(np.float32)

            # Backward
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            for j in range(d):
                np.add.at(gw[j], xi[:, j], grad)
            gw /= bsz

            gV = np.zeros_like(V)
            for i, j in pairs:
                vi = V[i, xi[:, i]]
                vj = V[j, xi[:, j]]
                grad_vj = grad[:, None] * vj
                grad_vi = grad[:, None] * vi
                np.add.at(gV[i], xi[:, i], grad_vj)
                np.add.at(gV[j], xi[:, j], grad_vi)
            gV /= bsz

            # L2
            gw += L2 * w
            gV += L2 * V
            gw0 += L2 * w0

            # Adam
            t += 1
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (math.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)

            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)

            m_V = 0.9 * m_V + 0.1 * gV
            v_V = 0.999 * v_V + 0.001 * gV * gV
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)

    # Save
    magic = 0x464D5442
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for tabular label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14); output is one byte class index (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 4 || nw != 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long rec_idx = 0; rec_idx < N; rec_idx++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", rec_idx, k, d); return 3; }
        float score = w0;
        for (int j = 0; j < d; j++) score += w[j * 256 + xi[j]];
        for (int i = 0; i < d; i++) {
            const float *vi = V + (i * 256 + xi[i]) * K;
            for (int j = i + 1; j < d; j++) {
                const float *vj = V + (j * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) score += vi[f] * vj[f];
            }
        }
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```