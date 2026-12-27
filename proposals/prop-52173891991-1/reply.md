```hypothesis
Family: label-poly2 — a degree-2 polynomial-feature softmax classifier. Each 8x8 digit is expanded to
linear terms x/16 plus all pairwise products xi*xj/256 (including squares): 64 + 64*65/2 = 2144 features,
then a multinomial linear model trained with Adam + L2. Pixel co-occurrence (paired ink between distinct
regions) is exactly what linear models miss and digits need; earlier records show poly reached 0.9895 dev
accuracy, above label-gbdt's 0.9791, and infer cost is one 2144-dot-product per item (~10-20k Ir/item,
cheaper than gbdt's 41743). Fixed hyperparameters (no tuning split needed): lr 3e-2, L2 1e-4, batch 64,
seed 1, max 150 epochs. Failure mode: if cross terms mostly add noise, dev accuracy falls to the
label-linear band (~0.96); that result would show the interaction features do not carry signal here.
Single-thread forced before numpy import so repeated training is byte-identical.
```
```python
"""label-poly2: degree-2 polynomial softmax for fixed-size byte label tasks (optdigits).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic seed 1, single thread)
Features: x/16 (d terms) plus all pairwise products xi*xj/256 with j>=i (d(d+1)/2 terms) -> F = d + d(d+1)/2.
Multinomial linear on these features, Adam lr 3e-2, L2 1e-4, minibatch 64, epochs min(150, ceil(600000/n)).
Weights format: int32 magic 0x504F4C59, d, C, F; float32 W[F][C], b[C]."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        if i + 4 + k > len(data):
            break
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # polynomial features: linear + pairwise (including squares)
    Xn = X.astype(np.float32) / 16.0
    cols = [Xn]
    for i in range(d):
        cols.append(Xn[:, i:i + 1] * Xn[:, i:])  # xi*xj for j >= i
    Z = np.concatenate(cols, axis=1)  # (n, F)
    F = Z.shape[1]

    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + (L2 * W).astype(np.float32)
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x504F4C59, d, C, F)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Features: x/16 plus pairwise products xi*xj/256 (j>=i). Scores = W^T f + b; argmax (first max wins).
 * Weights: int32 magic 0x504F4C59, d, C, F; float32 W[F][C], b[C]. Output: one byte per record, the class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (d < 1 || C < 1 || C > 256 || F != d + d * (d + 1) / 2 ||
        nw != 16 + 4L * ((long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * (size_t)C);
    unsigned char *xb = malloc((size_t)d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(xb, xi, (size_t)d);
        for (int c = 0; c < C; c++) s[c] = b[c];
        const float *w = W; /* rows follow the same order as train.py's columns */
        for (int j = 0; j < d; j++) {            /* linear terms */
            float f = xb[j] * (1.0f / 16.0f);
            for (int c = 0; c < C; c++) s[c] += f * w[c];
            w += C;
        }
        for (int j = 0; j < d; j++) {            /* pairwise j<=k */
            float a = xb[j] * (1.0f / 16.0f);
            for (int q = j; q < d; q++) {
                float f = a * (xb[q] * (1.0f / 16.0f));
                for (int c = 0; c < C; c++) s[c] += f * w[c];
                w += C;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```