```hypothesis
Factorization Machine (label-fm) with embedding size 8. Captures pairwise feature interactions crucial for tabular data like Adult (e.g., education×occupation) while keeping inference fast: 14 columns × 8 embeddings = 112 loads + O(k) ops per item. Beats label-linear (0.8524) by modeling interactions; if dev accuracy ≤ 0.8524 or Ir/item > 2000, the model fails its purpose.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes each of d columns as 256-value lookup tables
for linear weights and k-dim embeddings. Adam lr=3e-3, L2=1e-4, batch=64, epochs min(100, ceil(600000/n)).
Exports: int32 magic 0x464D31, d, k, C; float32 linear[d][256], emb[d][256][k] (row-major)."""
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    linear = np.zeros((d, 256), np.float32)
    emb = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)
    params = [linear, emb]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # forward
            lin_sum = np.zeros(bsz, np.float32)
            sum_emb = np.zeros((bsz, K), np.float32)
            sum_sq_emb = np.zeros((bsz, K), np.float32)
            for j in range(d):
                col = xb[:, j]
                lin_sum += linear[j, col]
                e = emb[j, col]               # (bsz, K)
                sum_emb += e
                sum_sq_emb += e * e
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq_emb, axis=1)
            logit = lin_sum + inter

            # softmax cross-entropy gradient (2 classes)
            # logits: [logit, 0] for class 0 and 1? We use single logit for class 1, class 0 is 0.
            # So p1 = sigmoid(logit), p0 = 1 - p1.
            # gradient w.r.t logit: p1 - y
            p1 = 1.0 / (1.0 + np.exp(-logit))
            g = (p1 - yb).astype(np.float32)  # (bsz,)

            # backward
            d_linear = np.zeros_like(linear)
            d_emb = np.zeros_like(emb)
            for j in range(d):
                col = xb[:, j]
                d_linear[j, col] += g
                e = emb[j, col]
                # d_inter/d_emb = g[:,None] * (sum_emb - e)
                d_emb[j, col] += g[:, None] * (sum_emb - e)

            # L2 regularization
            d_linear += L2 * linear
            d_emb += L2 * emb

            grads = [d_linear, d_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per column). Output: one byte class index (0 or 1). */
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
    if (C != 2 || K < 1 || d < 1 || nw != 16 + 4L * d * 256 * (1 + K)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin_sum = 0.0f;
        float sum_emb[K];
        float sum_sq_emb[K];
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_sq_emb[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = e[f];
                sum_emb[f] += val;
                sum_sq_emb[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_emb[f] * sum_emb[f] - sum_sq_emb[f];
        inter *= 0.5f;
        float logit = lin_sum + inter;
        float p1 = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```