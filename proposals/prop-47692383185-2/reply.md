```hypothesis
Propose label-fm: a factorization machine with small embeddings (K=2..16) trained via Adam.
All 14 features are effectively categorical (0..255), so pairwise interactions are cheap (91 dot products).
It should beat label-linear by capturing feature crosses; if dev accuracy ≤0.8524, the family is not worthwhile.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS_TUNE, EPOCHS_FULL = 3e-3, 1e-4, 64, 8, 20
K_CHOICES = [2, 4, 8, 16]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, w0, w, V):
    n, d = X.shape
    K = V.shape[2]
    linear = w0 + np.sum([w[j, X[:, j]] for j in range(d)], axis=0)
    E = np.stack([V[j, X[:, j]] for j in range(d)], axis=1)  # (n, d, K)
    sum_E = E.sum(axis=1)                 # (n, K)
    sum_E_sq = (E * E).sum(axis=1)        # (n, K)
    inter = 0.5 * ((sum_E * sum_E - sum_E_sq).sum(axis=1))
    return linear + inter

def fm_backward(X, y, logit, w0, w, V):
    n, d = X.shape
    K = V.shape[2]
    p = sigmoid(logit)
    grad_logit = (p - y).astype(np.float32)  # (n,)
    gw0 = grad_logit.mean()
    gw = np.zeros_like(w)
    gV = np.zeros_like(V)
    # precompute embeddings and sum_E
    E = np.stack([V[j, X[:, j]] for j in range(d)], axis=1)  # (n, d, K)
    sum_E = E.sum(axis=1)                 # (n, K)
    for j in range(d):
        vals = X[:, j]
        # linear weight gradient
        for v in range(256):
            mask = (vals == v)
            if mask.any():
                gw[j, v] = grad_logit[mask].mean()
        # embedding gradient
        Ej = E[:, j, :]                   # (n, K)
        other = sum_E - Ej                # (n, K)
        for v in range(256):
            mask = (vals == v)
            if mask.any():
                gV[j, v] = (grad_logit[mask, None] * other[mask]).mean(axis=0)
    # L2 regularization
    gw += L2 * w
    gV += L2 * V
    return gw0, gw, gV

def train_fm(X, y, K, epochs, rng):
    n, d = X.shape
    w0 = 0.0
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    params = [w0, w, V]
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logit = fm_forward(Xb, w0, w, V)
            gw0, gw, gV = fm_backward(Xb, yb, logit, w0, w, V)
            t += 1
            # Adam update
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    return w0, w, V

def evaluate(X, y, w0, w, V):
    logit = fm_forward(X, w0, w, V)
    pred = (logit > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_K, best_acc = K_CHOICES[0], -1.0
    for K in K_CHOICES:
        w0, w, V = train_fm(X_tr, y_tr, K, EPOCHS_TUNE, rng)
        acc = evaluate(X_tune, y_tune, w0, w, V)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on full data
    w0, w, V = train_fm(X, y, best_K, EPOCHS_FULL, rng)

    # write weights.bin
    # magic 0x464D3100, d, K, C=2
    out = struct.pack("<4i", 0x464D3100, d, best_K, 2)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || K < 1 || K > 16 || C != 2) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + (1L + (long)d * 256 + (long)d * 256 * K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_E = malloc(K * sizeof(float));
    float *sum_E_sq = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int j = 0; j < d; j++) linear += w[j * 256 + xi[j]];

        memset(sum_E, 0, K * sizeof(float));
        memset(sum_E_sq, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) {
                float val = v[u];
                sum_E[u] += val;
                sum_E_sq[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_E[u] * sum_E[u] - sum_E_sq[u];
        inter *= 0.5f;

        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_E); free(sum_E_sq);
    return 0;
}
```