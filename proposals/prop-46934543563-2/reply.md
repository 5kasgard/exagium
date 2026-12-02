```hypothesis
We propose a Factorization Machine (FM) family "label-fm". FMs model pairwise feature interactions via low-rank embeddings, which are known to excel on tabular data with mixed categorical/ordinal features like Adult. Each of the 14 fields gets a 256-entry embedding table (dimension K) plus a linear weight. The model computes a logit per class as w0 + sum_f w_f[x_f] + sum_{f1<f2} <V_f1[x_f1], V_f2[x_f2]>. K is chosen on the last 20% of train.in (tuning split). If dev accuracy does not exceed label-linear's 85.24% or inference cost exceeds ~2x label-linear, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Each of d fields has 256 categories (255=unseen).
Model: w0[C] + w[d,256,C] + V[d,256,K,C]. Logistic loss, Adam, L2. K tuned on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_SAMPLES = 200000
TUNE_EPOCHS = 50
K_CANDIDATES = [2, 4, 8, 16]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w0, w, V, K):
    """X: (B, d) uint8. Returns logits (B, C)."""
    B, d = X.shape
    C = w0.shape[0]
    logits = np.zeros((B, C), dtype=np.float32)
    for c in range(C):
        logits[:, c] = w0[c]
        # linear term
        for f in range(d):
            logits[:, c] += w[f, X[:, f], c]
        # interaction term via sum-of-vectors trick
        s = np.zeros((B, K), dtype=np.float32)
        for f in range(d):
            s += V[f, X[:, f], :, c]
        inter = 0.5 * (np.sum(s * s, axis=1))
        for f in range(d):
            inter -= 0.5 * np.sum(V[f, X[:, f], :, c] ** 2, axis=1)
        logits[:, c] += inter
    return logits


def fm_backward(X, y, logits, w0, w, V, K, L2):
    """Compute gradients for one batch. Returns dict of gradients."""
    B, d = X.shape
    C = w0.shape[0]
    # softmax gradient
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(B), y] -= 1.0
    P /= B  # (B, C)

    grad_w0 = np.zeros_like(w0)
    grad_w = np.zeros_like(w)
    grad_V = np.zeros_like(V)

    for c in range(C):
        g = P[:, c]  # (B,)
        grad_w0[c] = g.sum()
        # linear weight gradients
        for f in range(d):
            # scatter-add: for each example, add g[i] to w[f, X[i,f], c]
            np.add.at(grad_w[f, :, c], X[:, f], g)
        # embedding gradients
        # s_c = sum_f V[f, x_f]  (B, K)
        s = np.zeros((B, K), dtype=np.float32)
        for f in range(d):
            s += V[f, X[:, f], :, c]
        for f in range(d):
            # grad_V[f, x_f] += g[:, None] * (s - V[f, x_f])
            diff = s - V[f, X[:, f], :, c]  # (B, K)
            for k in range(K):
                np.add.at(grad_V[f, :, k, c], X[:, f], g * diff[:, k])

    # L2 regularization
    grad_w += L2 * w
    grad_V += L2 * V
    return grad_w0, grad_w, grad_V


def train_fm(X, y, K, epochs, samples, rng):
    n, d = X.shape
    C = 2
    # init
    w0 = np.zeros(C, dtype=np.float32)
    w = np.zeros((d, 256, C), dtype=np.float32)
    V = np.zeros((d, 256, K, C), dtype=np.float32)
    scale = math.sqrt(6.0 / (K + 1))
    for c in range(C):
        V[:, :, :, c] = rng.uniform(-scale, scale, (d, 256, K)).astype(np.float32)
        w[:, :, c] = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)

    params = [w0, w, V]
    state_m = [np.zeros_like(p) for p in params]
    state_v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(epochs, math.ceil(samples / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits = fm_forward(Xb, w0, w, V, K)
            gw0, gw, gV = fm_backward(Xb, yb, logits, w0, w, V, K, L2)
            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state_m[i], state_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return w0, w, V


def eval_acc(X, y, w0, w, V, K):
    logits = fm_forward(X, w0, w, V, K)
    pred = np.argmax(logits, axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    assert d == 14
    n = len(X)
    split = int(n * 0.8)
    idx_train, idx_val = np.arange(split), np.arange(split, n)
    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]

    rng = np.random.default_rng(SEED)
    best_K, best_acc = None, -1.0
    for K in K_CANDIDATES:
        # use a deterministic seed per K
        rng_k = np.random.default_rng(SEED + K)
        w0, w, V = train_fm(X_train, y_train, K, TUNE_EPOCHS, TUNE_SAMPLES, rng_k)
        acc = eval_acc(X_val, y_val, w0, w, V, K)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # final training on all data
    rng_final = np.random.default_rng(SEED + 1000 + best_K)
    w0, w, V = train_fm(X, y, best_K, MAX_EPOCHS, SAMPLES, rng_final)

    # write weights.bin
    # format: magic(4), d(4), K(4), C(4), w0[C], w[d,256,C], V[d,256,K,C] all float32 little-endian
    magic = 0x464D0001  # "FM" + version 1
    C = 2
    out = struct.pack("<4i", magic, d, best_K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + (long)C * 4 + (long)d * 256 * C * 4 + (long)d * 256 * K * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += (long)d * 256 * C;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * K);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = w0[c];
            // linear term
            for (int f = 0; f < d; f++) {
                scores[c] += w[((long)f * 256 + xi[f]) * C + c];
            }
            // interaction term
            memset(s, 0, K * sizeof(float));
            for (int f = 0; f < d; f++) {
                const float *v = V + (((long)f * 256 + xi[f]) * K + 0) * C + c;
                for (int kk = 0; kk < K; kk++) s[kk] += v[kk * C];
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += s[kk] * s[kk];
            for (int f = 0; f < d; f++) {
                const float *v = V + (((long)f * 256 + xi[f]) * K + 0) * C + c;
                for (int kk = 0; kk < K; kk++) inter -= v[kk * C] * v[kk * C];
            }
            scores[c] += 0.5f * inter;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(s);
    return 0;
}
```