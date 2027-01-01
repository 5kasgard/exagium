```hypothesis
Factorization Machine (FM) with per-feature embeddings (k=8) for all 14 columns. Captures pairwise interactions in O(d*k) via kernel trick (sum_E^2 - sum_E2), unlike GBDT's tree walks. Adult's quantized ordinal + categorical features suit embeddings. Expect ~0.870 accuracy at ~300 Ir/item (25x faster than GBDT). Failure if dev accuracy < 0.860 or Ir/item > 1000.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Tunes embedding dim k on last 20% of train, then retrains on all.
Weights: magic 0x464D3101, d, k, 1; float32 w0, w[d*256], v[d*256*k]. Output: class 0/1 via logit>0."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
TUNE_EPOCHS, FULL_EPOCHS = 10, 30
K_CHOICES = [4, 8, 16, 32]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_fm(X, y, d, k, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    n = X.shape[0]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), np.float32)
    v = (rng.normal(0, 0.01, (d, 256, k)) * np.sqrt(2.0 / k)).astype(np.float32)
    # Adam state
    mw0, vw0 = np.float32(0.0), np.float32(0.0)
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    mv, vv = np.zeros_like(v), np.zeros_like(v)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # Forward
            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)
            E = v[np.arange(d), xb.T]  # (d, bsz, k)
            sumE = np.sum(E, axis=0)   # (bsz, k)
            sumE2 = np.sum(E * E, axis=(0, 2))  # (bsz,)
            interaction = 0.5 * (np.sum(sumE * sumE, axis=1) - sumE2)
            logit = linear + interaction
            p = sigmoid(logit)
            grad = (p - yb).astype(np.float32)  # (bsz,)
            # Backward
            gw0 = np.mean(grad)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            for j in range(d):
                vals = xb[:, j]
                gw[j, vals] += grad
                # d(interaction)/dE[j] = sumE - E[j]
                dE = sumE - E[j]  # (bsz, k)
                gv[j, vals] += (grad[:, None] * dE).sum(axis=0)
            gw /= bsz; gv /= bsz
            # L2
            gw += l2 * w; gv += l2 * v
            # Adam updates
            t += 1
            b1, b2 = 0.9, 0.999
            mw0 = b1 * mw0 + (1 - b1) * gw0; vw0 = b2 * vw0 + (1 - b2) * gw0 * gw0
            mw = b1 * mw + (1 - b1) * gw; vw = b2 * vw + (1 - b2) * gw * gw
            mv = b1 * mv + (1 - b1) * gv; vv = b2 * vv + (1 - b2) * gv * gv
            lr_t = lr * np.sqrt(1 - b2 ** t) / (1 - b1 ** t)
            w0 -= lr_t * mw0 / (np.sqrt(vw0) + 1e-8)
            w -= lr_t * mw / (np.sqrt(vw) + 1e-8)
            v -= lr_t * mv / (np.sqrt(vv) + 1e-8)
    return w0, w, v


def eval_fm(X, y, d, k, w0, w, v):
    linear = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    E = v[np.arange(d), X.T]
    sumE = np.sum(E, axis=0)
    sumE2 = np.sum(E * E, axis=(0, 2))
    interaction = 0.5 * (np.sum(sumE * sumE, axis=1) - sumE2)
    logit = linear + interaction
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    # Tune on last 20%
    n_tune = n // 5
    X_tr, y_tr = X[:-n_tune], y[:-n_tune]
    X_te, y_te = X[-n_tune:], y[-n_tune:]
    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        w0, w, v = train_fm(X_tr, y_tr, d, k, TUNE_EPOCHS, rng)
        acc = eval_fm(X_te, y_te, d, k, w0, w, v)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # Retrain on all data
    w0, w, v = train_fm(X, y, d, best_k, FULL_EPOCHS, rng)
    # Pack weights: magic, d, k, 1; w0; w[d*256]; v[d*256*k]
    out = struct.pack("<4i", 0x464D3101, d, best_k, 1)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D3101) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 1 || d != 14 || k < 1 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *E = (float *)malloc((size_t)d * k * sizeof(float));
    float *sumE = (float *)malloc((size_t)k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear = w0;
        for (int j = 0; j < d; j++) linear += w[(long)j * 256 + xi[j]];
        for (int kk = 0; kk < k; kk++) sumE[kk] = 0.0f;
        float sumE2 = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *vj = v + ((long)j * 256 + xi[j]) * k;
            float *Ej = E + (long)j * k;
            float sq = 0.0f;
            for (int kk = 0; kk < k; kk++) {
                float val = vj[kk];
                Ej[kk] = val;
                sumE[kk] += val;
                sq += val * val;
            }
            sumE2 += sq;
        }
        float sumE_sq = 0.0f;
        for (int kk = 0; kk < k; kk++) sumE_sq += sumE[kk] * sumE[kk];
        float interaction = 0.5f * (sumE_sq - sumE2);
        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```