```hypothesis
Family: label-fm (factorization machine). It adds low-rank pairwise interactions between the 14 byte-wide fields, which are crucial for tabular data like Adult (e.g., education × occupation). A rank-8 FM has ~3k more params than linear but stays O(d²k) at inference (~1k FLOPs). It should beat label-linear's 0.8524; if it doesn't, the interactions aren't learnable with this data/regularization.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each of the d=14 bytes as a categorical field with 256 values (0..255).
Model: y = b + sum_f W[f][x_f] + sum_{f1<f2} <V[f1][x_f1], V[f2][x_f2]>
Exported as: magic(0x464D3130), d, k, C; float32 W[d][256], V[d][256][k], b."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 300000, 50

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
    rng = np.random.default_rng(SEED)

    # FM parameters: W[d, 256], V[d, 256, K], b
    W = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    b = np.float32(0.0)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # forward
            linear = b + np.sum(W[np.arange(d)[:, None], xb.T], axis=0)  # [bs]
            # pairwise: sum_{f1<f2} dot(V[f1][x_f1], V[f2][x_f2])
            pair = np.zeros(bs, np.float32)
            for f1 in range(d):
                v1 = V[f1, xb[:, f1]]  # [bs, K]
                for f2 in range(f1 + 1, d):
                    v2 = V[f2, xb[:, f2]]
                    pair += np.sum(v1 * v2, axis=1)
            logits = linear + pair  # [bs]

            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            p[yb == 1] -= 1.0
            p[yb == 0] += 1.0  # actually p - y_onehot, but y is 0/1
            # gradient wrt logits: p - y
            grad_logits = p / bs  # [bs]

            # gradients
            grad_b = np.sum(grad_logits)
            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)

            # linear part gradient
            for f in range(d):
                np.add.at(grad_W[f], xb[:, f], grad_logits)

            # pairwise gradient
            for f1 in range(d):
                v1 = V[f1, xb[:, f1]]  # [bs, K]
                for f2 in range(f1 + 1, d):
                    v2 = V[f2, xb[:, f2]]
                    g = grad_logits[:, None]  # [bs, 1]
                    grad_V[f1, xb[:, f1]] += g * v2
                    grad_V[f2, xb[:, f2]] += g * v1

            # L2 regularization
            grad_W += L2 * W
            grad_V += L2 * V
            grad_b += L2 * b

            # Adam update
            t += 1
            # W
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)
            # V
            mV = beta1 * mV + (1 - beta1) * grad_V
            vV = beta2 * vV + (1 - beta2) * grad_V * grad_V
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)
            # b
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # export
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<4i", magic, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1).
 * Weights format: magic(0x464D3130), d, K, C; float32 W[d][256], V[d][256][K], b. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K <= 0 || K > 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4 + 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(wb + 16);
    const float *V = (const float *)(wb + 16 + (size_t)d * 256 * 4);
    const float *b = (const float *)(wb + 16 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vbuf = malloc((size_t)d * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = b[0];
        // linear term
        for (int f = 0; f < d; f++) score += W[f * 256 + xi[f]];
        // pairwise: load V[f][xi[f]] into contiguous buffer
        for (int f = 0; f < d; f++) {
            const float *src = V + ((size_t)f * 256 + xi[f]) * K;
            memcpy(vbuf + (size_t)f * K, src, K * sizeof(float));
        }
        for (int f1 = 0; f1 < d; f1++) {
            const float *v1 = vbuf + (size_t)f1 * K;
            for (int f2 = f1 + 1; f2 < d; f2++) {
                const float *v2 = vbuf + (size_t)f2 * K;
                for (int kk = 0; kk < K; kk++) score += v1[kk] * v2[kk];
            }
        }
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```