```hypothesis
Family: label-emb (learned per-feature byte embeddings + linear head).
Why: The current label-linear uses fixed one-hot/z-score encodings; learned embeddings can discover better
representations for the 255 quantile bins and categorical indices, especially for ordinal features where
adjacent bins should have similar embeddings. A small embedding dimension (K=8) keeps inference fast
(~d*K*C FLOPs) and the weights file tiny. We tune K on the last 20% of train.in.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 2× label-linear.
```

```python
"""label-emb: learned per-feature byte embeddings + linear classifier.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: magic 0x454D424C ('LMBE'), int32 d, K, C; float32 T[d][256][C]; float32 bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [4, 8, 16]  # embedding dimension candidates


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval_split(X, y, tune_frac=0.2):
    n = X.shape[0]
    t = int(n * (1 - tune_frac))
    return X[:t], y[:t], X[t:], y[t:]


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of CE loss w.r.t. logits, shape (batch, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]

    # Tuning split (last 20% in file order)
    X_tr, y_tr, X_te, y_te = train_eval_split(X, y)

    rng = np.random.default_rng(SEED)
    best_K, best_acc = K_CHOICES[0], -1.0

    for K in K_CHOICES:
        # Parameters: embeddings [d, 256, K], weight [d*K, C], bias [C]
        emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
        W = np.zeros((d * K, C), np.float32)
        b = np.zeros(C, np.float32)
        params = [emb, W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        n_tr = X_tr.shape[0]
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
        for _ in range(epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                xb, yb = X_tr[idx], y_tr[idx]
                # Forward: lookup embeddings and sum
                z = np.zeros((len(xb), d * K), np.float32)
                for j in range(d):
                    z[:, j * K:(j + 1) * K] = emb[j, xb[:, j]]
                logits = z @ W + b
                # Gradient
                g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
                # Backprop
                g_W = z.T @ g_logits + L2 * W
                g_b = g_logits.sum(0)
                g_z = g_logits @ W.T
                g_emb = np.zeros_like(emb)
                for j in range(d):
                    # Accumulate gradients per byte value
                    for v in range(256):
                        mask = (xb[:, j] == v)
                        if mask.any():
                            g_emb[j, v] = g_z[mask, j * K:(j + 1) * K].sum(0)
                g_emb += L2 * emb
                # Adam update
                grads = [g_emb, g_W, g_b]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Evaluate on tuning split
        z_te = np.zeros((X_te.shape[0], d * K), np.float32)
        for j in range(d):
            z_te[:, j * K:(j + 1) * K] = emb[j, X_te[:, j]]
        pred = (z_te @ W + b).argmax(1)
        acc = (pred == y_te).mean()
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Retrain on full data with best_K
    K = best_K
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    W = np.zeros((d * K, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            z = np.zeros((len(xb), d * K), np.float32)
            for j in range(d):
                z[:, j * K:(j + 1) * K] = emb[j, xb[:, j]]
            logits = z @ W + b
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)
            g_W = z.T @ g_logits + L2 * W
            g_b = g_logits.sum(0)
            g_z = g_logits @ W.T
            g_emb = np.zeros_like(emb)
            for j in range(d):
                for v in range(256):
                    mask = (xb[:, j] == v)
                    if mask.any():
                        g_emb[j, v] = g_z[mask, j * K:(j + 1) * K].sum(0)
            g_emb += L2 * emb
            grads = [g_emb, g_W, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Fold embeddings into per-byte per-class lookup tables T[d][256][C]
    T = np.zeros((d, 256, C), np.float32)
    for j in range(d):
        T[j] = emb[j] @ W[j * K:(j + 1) * K]

    # Write weights.bin
    magic = 0x454D424C  # 'LMBE'
    out = struct.pack("<4i", magic, d, K, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Weights: magic 0x454D424C, int32 d, K, C; float32 T[d][256][C]; float32 bias[C].
 * Input record: d bytes. Output: 1 byte class index (argmax, first max wins). */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *bias = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```