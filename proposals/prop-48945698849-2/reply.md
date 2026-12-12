```hypothesis
A factorization machine (FM) captures pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical/ordinal features. It adds only O(d*k) parameters and inference cost, so it should beat label-linear (0.8524) with modest overhead. If dev accuracy is not above label-linear, the model does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot-product interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3100, d, k, C; float32 w0, W_lin[d*256], Emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
L2 = 1e-4
LR_GRID = [1e-3, 3e-3, 1e-2]
K_GRID = [4, 8, 16]
EPOCHS_TUNE = 30
EPOCHS_FULL = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_fm(X, y, X_val, y_val, k, lr, l2, epochs, rng):
    n, d = X.shape
    C = 2
    # parameters
    w0 = np.float32(0.0)
    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    Emb = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_E = np.zeros_like(Emb); v_E = np.zeros_like(Emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)
            # forward
            linear = w0 + W_lin[np.arange(d), xb.T].sum(axis=0)  # (B,)
            emb = Emb[np.arange(d), xb.T].transpose(1, 0, 2)     # (B, d, k)
            sum_v = emb.sum(axis=1)                              # (B, k)
            sum_v_sq = (emb * emb).sum(axis=1)                   # (B, k)
            interaction = 0.5 * ((sum_v * sum_v - sum_v_sq).sum(axis=1))
            logits = linear + interaction
            probs = 1.0 / (1.0 + np.exp(-logits))
            diff = probs - yb                                    # (B,)
            # gradients
            # dL/dlogit = diff
            # linear grad
            g_w0 = diff.mean()
            g_W = np.zeros_like(W_lin)
            np.add.at(g_W, (np.arange(d)[:, None], xb.T), diff / B)
            g_W += l2 * W_lin
            # embedding grad
            g_E = np.zeros_like(Emb)
            # dL/ds = diff[:, None] * sum_v   (B, k)
            ds = diff[:, None] * sum_v
            # dL/demb = ds[:, None, :] - diff[:, None, None] * emb
            g_emb = ds[:, None, :] - diff[:, None, None] * emb   # (B, d, k)
            for j in range(d):
                np.add.at(g_E[j], xb[:, j], g_emb[:, j] / B)
            g_E += l2 * Emb
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            W_lin -= lr * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)
            # Emb
            m_E = beta1 * m_E + (1 - beta1) * g_E
            v_E = beta2 * v_E + (1 - beta2) * g_E * g_E
            Emb -= lr * (m_E / (1 - beta1 ** t)) / (np.sqrt(v_E / (1 - beta2 ** t)) + eps)
    # validation accuracy
    if X_val is not None:
        linear = w0 + W_lin[np.arange(d), X_val.T].sum(axis=0)
        emb = Emb[np.arange(d), X_val.T].transpose(1, 0, 2)
        sum_v = emb.sum(axis=1)
        sum_v_sq = (emb * emb).sum(axis=1)
        interaction = 0.5 * ((sum_v * sum_v - sum_v_sq).sum(axis=1))
        logits = linear + interaction
        probs = 1.0 / (1.0 + np.exp(-logits))
        pred = (probs > 0.5).astype(np.int64)
        val_acc = accuracy(y_val, pred)
    else:
        val_acc = 0.0
    return w0, W_lin, Emb, val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1.0
    best_k = K_GRID[0]
    best_lr = LR_GRID[0]
    base_rng = np.random.default_rng(SEED)
    for k in K_GRID:
        for lr in LR_GRID:
            rng = np.random.default_rng(SEED)  # same init for each config
            _, _, _, val_acc = train_fm(X_train, y_train, X_tune, y_tune, k, lr, L2, EPOCHS_TUNE, rng)
            if val_acc > best_acc:
                best_acc = val_acc
                best_k = k
                best_lr = lr

    # retrain on full data
    rng = np.random.default_rng(SEED)
    w0, W_lin, Emb, _ = train_fm(X, y, None, None, best_k, best_lr, L2, EPOCHS_FULL, rng)

    # pack weights
    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, best_k, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += Emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *W_lin = p; p += d * 256;
    const float *Emb = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear = w0;
        for (int kk = 0; kk < k; kk++) { sum_v[kk] = 0.0f; sum_v_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            linear += W_lin[j * 256 + idx];
            const float *e = Emb + (j * 256 + idx) * k;
            for (int kk = 0; kk < k; kk++) {
                float v = e[kk];
                sum_v[kk] += v;
                sum_v_sq[kk] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < k; kk++) interaction += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v_sq[kk]);
        float logit = linear + interaction;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v); free(sum_v_sq);
    return 0;
}
```