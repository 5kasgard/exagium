```hypothesis
Factorization Machine (FM) with 8 latent factors, treating each of the 14 byte columns as a categorical feature with 256 values. FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed ordinal/categorical columns. The model adds only ~32k parameters (vs. linear's ~3.5k) and computes 91 dot products of size 8 per example, keeping inference fast. If dev accuracy does not exceed label-linear's 0.8524, or if instruction count surpasses label-mlp16's 2325 Ir/item, the FM's interaction benefit does not justify its cost.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    y_bin = (2 * y - 1).astype(np.float32)  # -1, 1
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    b = np.float32(0.0)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yb = y_bin[idx]
            B = len(idx)

            linear = np.zeros(B, dtype=np.float32)
            for j in range(d):
                linear += W[j, x[:, j]]

            emb = [V[j, x[:, j]] for j in range(d)]
            inter = np.zeros(B, dtype=np.float32)
            for i in range(d):
                vi = emb[i]
                for j in range(i + 1, d):
                    inter += np.sum(vi * emb[j], axis=1)

            scores = linear + inter + b
            z = yb * scores
            sigmoid = 1.0 / (1.0 + np.exp(-z))
            grad_score = -yb * (1.0 - sigmoid)

            grad_W = np.zeros_like(W)
            for j in range(d):
                np.add.at(grad_W[j], x[:, j], grad_score)
            grad_W /= B
            grad_W += L2 * W

            grad_V = np.zeros_like(V)
            for i in range(d):
                sum_other = np.zeros((B, K), dtype=np.float32)
                for j in range(d):
                    if j != i:
                        sum_other += emb[j]
                for b_idx in range(B):
                    val = x[b_idx, i]
                    grad_V[i, val] += grad_score[b_idx] * sum_other[b_idx]
            grad_V /= B
            grad_V += L2 * V

            grad_b = np.mean(grad_score)

            t += 1
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            W -= LR * (mW / (1 - beta1 ** t)) / (np.sqrt(vW / (1 - beta2 ** t)) + eps)

            mV = beta1 * mV + (1 - beta1) * grad_V
            vV = beta2 * vV + (1 - beta2) * grad_V * grad_V
            V -= LR * (mV / (1 - beta1 ** t)) / (np.sqrt(vV / (1 - beta2 ** t)) + eps)

            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b * grad_b
            b -= LR * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)

    magic = 0x464D3132
    out = struct.pack("<4i", magic, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (d * 256 + d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + d * 256;
    const float *b = V + d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = b[0];
        for (int j = 0; j < d; j++) {
            score += W[j * 256 + xi[j]];
        }
        for (int i1 = 0; i1 < d; i1++) {
            const float *vi = V + (i1 * 256 + xi[i1]) * K;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *vj = V + (i2 * 256 + xi[i2]) * K;
                for (int kk = 0; kk < K; kk++) {
                    score += vi[kk] * vj[kk];
                }
            }
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```