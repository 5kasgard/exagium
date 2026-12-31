```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: Adult has mixed ordinal/categorical features; FM captures pairwise interactions efficiently with low-rank embeddings, known to excel on tabular data (e.g., CTR prediction). It adds only O(d * 256 * k) parameters (k=8) and O(d*k) inference cost, so it should beat linear at similar speed.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >20%.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes each byte as categorical (0..255). FM with bias, linear weights per value, and k-dim embeddings per value. Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))). Chooses k∈{4,8,16} on last 20% tuning split, then retrains on all data. Exports: magic 0x464D5442, d, k, C; float32 w0, W[d][256], E[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_tuning(X, y):
    n = X.shape[0]
    cut = int(0.8 * n)
    return X[:cut], y[:cut], X[cut:], y[cut:]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, w0, W, E, k):
    """X: (B, d) uint8. Returns logits (B,)"""
    B, d = X.shape
    linear = w0 + np.sum(W[np.arange(d), X.T], axis=0)  # (B,)
    sum_emb = np.zeros((B, k), dtype=np.float32)
    sum_emb_sq = np.zeros((B, k), dtype=np.float32)
    for j in range(d):
        emb = E[j, X[:, j]]          # (B, k)
        sum_emb += emb
        sum_emb_sq += emb * emb
    interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    return linear + interaction


def fm_backward(X, y, w0, W, E, k, logits, lr, l2):
    """SGD step with Adam state (handled outside). Returns gradients for w0, W, E."""
    B, d = X.shape
    p = sigmoid(logits)
    dlogit = (p - y) / B                        # (B,)
    gw0 = np.sum(dlogit)
    gW = np.zeros_like(W)
    gE = np.zeros_like(E)
    # Recompute sum_emb for interaction gradient
    sum_emb = np.zeros((B, k), dtype=np.float32)
    for j in range(d):
        sum_emb += E[j, X[:, j]]
    for j in range(d):
        vals = X[:, j]
        gW[j, vals] += dlogit
        emb = E[j, vals]                       # (B, k)
        # d(interaction)/dE = dlogit * (sum_emb - emb)
        gE[j, vals] += dlogit[:, None] * (sum_emb - emb)
    # L2 regularization
    gW += l2 * W
    gE += l2 * E
    return gw0, gW, gE


def train_fm(X, y, k, rng, epochs):
    n, d = X.shape
    w0 = 0.0
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    E = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    mw0, vw0 = 0.0, 0.0
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = fm_forward(xb, w0, W, E, k)
            gw0, gW, gE = fm_backward(xb, yb, w0, W, E, k, logits, LR, L2)
            t += 1
            # Adam updates
            mw0 = 0.9 * mw0 + 0.1 * gw0
            vw0 = 0.999 * vw0 + 0.001 * gw0 * gw0
            w0 -= LR * (mw0 / (1 - 0.9 ** t)) / (np.sqrt(vw0 / (1 - 0.999 ** t)) + 1e-8)
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            mE = 0.9 * mE + 0.1 * gE
            vE = 0.999 * vE + 0.001 * gE * gE
            E -= LR * (mE / (1 - 0.9 ** t)) / (np.sqrt(vE / (1 - 0.999 ** t)) + 1e-8)
    return w0, W, E


def evaluate(X, y, w0, W, E, k):
    logits = fm_forward(X, w0, W, E, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Split tuning (last 20%)
    X_tr, y_tr, X_tune, y_tune = split_tuning(X, y)
    n_tr = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))

    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        w0, W, E = train_fm(X_tr, y_tr, k, rng, epochs)
        acc = evaluate(X_tune, y_tune, w0, W, E, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data with best_k
    n_full = X.shape[0]
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    w0, W, E = train_fm(X, y, best_k, rng, epochs_full)

    # Write weights.bin: magic, d, k, C; w0; W[d][256]; E[d][256][k] (all float32 little-endian)
    magic = 0x464D5442  # "FMTB"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += np.array(w0, dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class (0 or 1).
 * Weights format: int32 magic(0x464D5442), d, k, C; float32 w0, W[d][256], E[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d < 1 || k < 1 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *W = p; p += (long)d * 256;
    const float *E = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_emb_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float logit = w0;
        for (int u = 0; u < k; u++) { sum_emb[u] = 0.0f; sum_emb_sq[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += W[(long)j * 256 + v];
            const float *emb = E + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float e = emb[u];
                sum_emb[u] += e;
                sum_emb_sq[u] += e * e;
            }
        }
        float interaction = 0.0f;
        for (int u = 0; u < k; u++) {
            interaction += sum_emb[u] * sum_emb[u] - sum_emb_sq[u];
        }
        logit += 0.5f * interaction;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```