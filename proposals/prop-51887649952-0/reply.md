```hypothesis
Family: label-quad — multinomial logistic regression on quadratic features (all pixel products x_i*x_j for i<=j, 2080 features, plus 64 linear) for fixed-size byte label tasks. Optdigits digits are distinguished largely by which pixel pairs are jointly inked; a learned full quadratic boundary on 64 inputs should sit between linear (0.9613) and boosted trees (0.9791) while remaining a single convex-trained model with tiny variance. Features are z-scored on train; Adam, L2, minibatch, fixed seed, so weights.bin is byte-reproducible. Cost: ~21.5k multiply-adds per item in C, comparable to label-gbdt's 41.7k instructions. Falsification: dev accuracy below ~0.979 (fails to beat gbdt) with no cost win would show quadratic interactions do not capture what trees learn here; training instability or accuracy near linear would show the model is under-powered for the task.
```
```python
"""label-quad: softmax regression over quadratic features (pixel products, upper triangle i<=j)
plus linear terms, for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: for a d-byte record, d(d+1)/2 products x_i*x_j (i<=j) followed by d raw bytes; each z-scored
on training data (sd floor 1e-4). Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x51444331, d, C, F; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x51444331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    iu, ju = np.triu_indices(d)
    Q = (X[:, iu].astype(np.float32) * X[:, ju].astype(np.float32))
    Z = np.concatenate([Q, X.astype(np.float32)], axis=1)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd < 1e-4] = 1.0
    Z = (Z - mu) / sd
    rng = np.random.default_rng(SEED)
    F = Z.shape[1]
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, -(-SAMPLES // n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            gW = (z.T @ P) / len(yy) + L2 * W
            gb = P.sum(axis=0) / len(yy)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, C, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-quad: softmax over quadratic features. ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x51444331, d, C, F; float32 mu[F], sd[F], W[F][C] (row-major), b[C].
 * F = d + d*(d+1)/2; features are products x_i*x_j (i<=j, same order as np.triu_indices),
 * then raw bytes; each z-scored with (f - mu)/sd. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x51444331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (d < 1 || d > 64 || C < 1 || C > 256 || F != d + d * (d + 1) / 2 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int f = 0;
        for (int a = 0; a < d; a++)
            for (int c = a; c < d; c++)
                feat[f++] = (float)xi[a] * (float)xi[c];
        for (int a = 0; a < d; a++) feat[f++] = (float)xi[a];
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            float v = (feat[j] - mu[j]) / sd[j];
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) s[c] += v * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```