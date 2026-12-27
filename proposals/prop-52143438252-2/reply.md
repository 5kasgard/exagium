```hypothesis
Family: label-quad — degree-2 polynomial multinomial logistic regression. Features are all 64 scaled
linear terms (pixel/16) plus all 2080 pairwise products v_i*v_j (i<=j), trained with Adam softmax
regression (deterministic seed). Handwritten-digit classes are separated largely by pairwise pixel
co-occurrences (stroke overlaps, holes, aspect interactions), so explicit quadratic features should
capture what the linear model misses without needing a hidden layer; earlier answers saw poly reach
0.9895, above label-gbdt's 0.9791, and infer is a single sparse-ish dot product (~21k mult-adds,
comparable to or cheaper than gbdt's 41.7k Ir/item). Settings (lr, L2) are chosen on the card's
tuning split (last 20% of train.in), then the model is retrained on all of train. Failure sign:
dev accuracy at or below 0.9791, which would mean quadratic interactions overfit or are the wrong
inductive bias for optdigits.
```
```python
"""label-quad: degree-2 polynomial multinomial logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features: 64 linear terms v_i (v = pixel/16) plus all pairwise products v_i*v_j for i<=j (2080).
Softmax regression trained with Adam, minibatch 64, fixed epochs. (lr, L2) chosen on the card's
tuning split (last 20% of train.in, file order), then retrained on all of train.
Weights: int32 magic 0x51504F31, d, C, F; F int16 pairs (i,j) with i<=j; float32 Wq[F][C],
float32 Wlin[d][C], float32 b[C]."""
import json, struct, sys

import numpy as np

SEED, BATCH, TUNE_EPOCHS, FINAL_EPOCHS = 1, 64, 120, 200
LRS, L2S = [0.01, 0.03, 0.06], [1e-4, 1e-3]
MAGIC = 0x51504F31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quad_pairs(d):
    return [(i, j) for i in range(d) for j in range(i, d)]


def build_feats(X, pairs):
    Xf = X.astype(np.float32) / np.float32(16.0)
    I = np.array([p[0] for p in pairs], dtype=np.intp)
    J = np.array([p[1] for p in pairs], dtype=np.intp)
    return np.concatenate([Xf, Xf[:, I] * Xf[:, J]], axis=1)


def fit(Z, y, C, lr, l2, seed, epochs):
    n, k = Z.shape
    rng = np.random.default_rng(seed)
    W = np.zeros((k, C), np.float32); b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + np.float32(l2) * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            W -= lr * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def accuracy(W, b, Z, y):
    return float(((Z @ W + b).argmax(axis=1) == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    pairs = quad_pairs(d)
    Z = build_feats(X, pairs)
    n = Z.shape[0]

    # choose (lr, L2) on the tuning split: train on first 80%, score on last 20%
    ntr = n - n // 5
    best, best_cfg = -1.0, (LRS[0], L2S[0])
    for li, lr in enumerate(LRS):
        for lj, l2 in enumerate(L2S):
            W, b = fit(Z[:ntr], y[:ntr], C, lr, l2, SEED + 100 * li + 10 * lj, TUNE_EPOCHS)
            acc = accuracy(W, b, Z[ntr:], y[ntr:])
            if acc > best + 1e-12:
                best, best_cfg = acc, (lr, l2)
    lr, l2 = best_cfg

    W, b = fit(Z, y, C, lr, l2, SEED, FINAL_EPOCHS)
    Wq = W[d:].astype("<f4"); Wlin = W[:d].astype("<f4"); bb = b.astype("<f4")
    out = struct.pack("<4i", MAGIC, d, C, len(pairs))
    out += np.array(pairs, dtype="<i2").tobytes()
    out += Wq.tobytes() + Wlin.tobytes() + bb.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-quad: degree-2 polynomial softmax, ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel counts 0..16); output is one byte, the argmax class
 * (first max wins). Features: v_i (v = x/16) and v_i*v_j for the stored pairs (i<=j).
 * Format: int32 magic 0x51504F31, d, C, F; F int16 pairs; float32 Wq[F][C], Wlin[d][C], b[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, C, F;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&F, wb + 12, 4);
    if (magic != 0x51504F31) { fprintf(stderr, "bad weights\n"); return 3; }
    if (d < 1 || d > 4096 || C < 1 || C > 256 || F < 0 ||
        nw != 16 + 4L * F + 4L * F * C + 4L * d * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int16_t *pr = (const int16_t *)(wb + 16);
    for (long f = 0; f < F; f++)
        if (pr[2 * f] < 0 || pr[2 * f] >= d || pr[2 * f + 1] < pr[2 * f] || pr[2 * f + 1] >= d) {
            fprintf(stderr, "bad pair\n"); return 3;
        }
    const float *Wq = (const float *)(wb + 16 + 4L * F);
    const float *Wlin = Wq + (long)F * C;
    const float *bb = Wlin + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v = malloc(sizeof(float) * d);
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (float)xi[j] / 16.0f;
        for (int c = 0; c < C; c++) acc[c] = bb[c];
        for (int j = 0; j < d; j++) {
            float a = v[j];
            const float *w = Wlin + (long)j * C;
            for (int c = 0; c < C; c++) acc[c] += a * w[c];
        }
        for (int f = 0; f < F; f++) {
            float a = v[pr[2 * f]] * v[pr[2 * f + 1]];
            const float *w = Wq + (long)f * C;
            for (int c = 0; c < C; c++) acc[c] += a * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```