```hypothesis
Family: label-fm (Factorization Machine). The Adult input is 14 pre-binned bytes (256 levels each), ideal for FM's per-value embeddings. FMs capture all pairwise interactions in O(dK) time (d=14, K=8) and are strong on tabular data. Expected to beat label-linear (0.8524) and approach label-gbdt (0.8664) at ~3x linear's cost. Failure mode: if ordinal features require explicit monotonic encoding or K=8 is insufficient, accuracy may not exceed linear.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Grid-searches K on tuning split (last 20%),
then trains on all data. Exports: magic 0x464D31, d, K, C; float32 w[d][256], V[d][256][K], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-5, 256, 600000, 100
K_GRID = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, d, K, C, rng, n_epochs):
    n = X.shape[0]
    w = np.zeros((d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    b = np.float32(0.0)
    y_pm = (y * 2 - 1).astype(np.float32)  # {-1, 1}
    mw, mV, mb = np.zeros_like(w), np.zeros_like(V), np.float32(0.0)
    vw, vV, vb = np.zeros_like(w), np.zeros_like(V), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yy = X[idx], y_pm[idx]
            bs = len(yy)
            linear = b + np.sum(w[np.arange(d)[:, None], xi.T], axis=0)
            v_sum = np.sum(V[np.arange(d)[:, None], xi.T], axis=0)
            v_sq_sum = np.sum(V[np.arange(d)[:, None], xi.T] ** 2, axis=0)
            inter = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)
            score = linear + inter
            z = yy * score
            sig = 1.0 / (1.0 + np.exp(z))
            grad = -yy * sig
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            gb = np.float32(0.0)
            for j in range(d):
                v = xi[:, j]
                np.add.at(gw[j], v, grad)
                for k in range(K):
                    vk = V[j, v, k]
                    v_sum_k = v_sum[np.arange(bs), k]
                    v_sq = vk * vk
                    gV[j, v, k] += grad * (v_sum_k - vk)
            gb = grad.sum()
            gw += L2 * w
            gV += L2 * V
            t += 1
            for arr, m, v, g in [(w, mw, vw, gw), (V, mV, vV, gV)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                arr -= LR * m_hat / (np.sqrt(v_hat) + eps)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            b -= LR * mb_hat / (math.sqrt(vb_hat) + eps)
    return w, V, b


def accuracy(X, y, w, V, b, d, K):
    linear = b + np.sum(w[np.arange(d)[:, None], X.T], axis=0)
    v_sum = np.sum(V[np.arange(d)[:, None], X.T], axis=0)
    v_sq_sum = np.sum(V[np.arange(d)[:, None], X.T] ** 2, axis=0)
    inter = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)
    score = linear + inter
    pred = (score > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    n_tune = int(0.2 * n)
    idx = np.arange(n)
    rng.shuffle(idx)
    tune_idx, train_idx = idx[:n_tune], idx[n_tune:]
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[tune_idx], y[tune_idx]
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
    best_K, best_acc = K_GRID[0], -1
    for K in K_GRID:
        w, V, b = train_fm(X_tr, y_tr, d, K, C, np.random.default_rng(SEED), n_epochs)
        acc = accuracy(X_te, y_te, w, V, b, d, K)
        if acc > best_acc:
            best_acc, best_K = acc, K
    w, V, b = train_fm(X, y, d, best_K, C, np.random.default_rng(SEED),
                       min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    out = struct.pack("<4i", 0x464D31, d, best_K, C)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += np.array([b], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for binary label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (0 or 1). */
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
    if (C != 2 || K < 1 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (1 + K) + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)d * 256;
    const float b = V[(long)d * 256 * K];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * K);
    float *v_sq_sum = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = b;
        for (int kk = 0; kk < K; kk++) v_sum[kk] = 0.0f, v_sq_sum[kk] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += w[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = Vj[kk];
                v_sum[kk] += val;
                v_sq_sum[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = v_sum[kk];
            inter += s * s - v_sq_sum[kk];
        }
        inter *= 0.5f;
        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```