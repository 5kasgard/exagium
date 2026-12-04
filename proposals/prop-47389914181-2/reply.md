```hypothesis
Factorization Machine (FM) family: adds pairwise feature interactions via low-rank embeddings to a linear model.
Adult income prediction benefits from feature crosses (e.g., education × occupation); FM captures these efficiently.
Inference cost is O(d·k) per item (d=14, k≤16), comparable to label-linear.
If dev accuracy ≤ 0.8524 (label-linear) or CPU cost exceeds label-linear significantly, the model fails its goal.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x464D5442, d, k, C; float32 T[d][256][k+1] (embedding k, linear weight 1), bias."""
import json, math, struct, sys

import numpy as np

# Tuning grid: (k, lr)
CONFIGS = [(4, 0.01), (8, 0.01), (16, 0.01), (8, 0.03), (4, 0.03), (16, 0.03)]
L2 = 1e-4
BATCH = 64
TUNE_EPOCHS = 30
FINAL_EPOCHS = 50
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_fm(X, y, k, lr, l2, batch, epochs, seed, X_val=None, y_val=None):
    """Train FM on (X,y). If validation set given, return best model by val accuracy."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    # Parameters: embeddings (d, 256, k), linear weights (d, 256), bias (1)
    E = (rng.normal(0, 0.01, (d, 256, k)).astype(np.float32))
    W = np.zeros((d, 256), dtype=np.float32)
    b = np.float32(0.0)
    # Adam state
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    best_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            linear = np.full(B, b, dtype=np.float32)
            S = np.zeros((B, k), dtype=np.float32)
            S2 = np.zeros((B, k), dtype=np.float32)
            for f in range(d):
                v = xb[:, f]                 # (B,)
                linear += W[f, v]
                emb = E[f, v]                # (B, k)
                S += emb
                S2 += emb * emb
            FM = 0.5 * np.sum(S * S - S2, axis=1)
            logit = linear + FM
            p = sigmoid(logit)
            dlogit = (p - yb).astype(np.float32)   # (B,)

            # Gradients
            db = np.sum(dlogit) / B
            dE = np.zeros_like(E)
            dW = np.zeros_like(W)
            for f in range(d):
                v = xb[:, f]
                # linear weight gradient
                np.add.at(dW[f], v, dlogit)
                # embedding gradient: dlogit * (S - emb)
                emb = E[f, v]
                grad_emb = dlogit[:, None] * (S - emb)
                np.add.at(dE[f], v, grad_emb)

            # L2 regularization
            dW += l2 * W
            dE += l2 * E

            # Adam update
            t += 1
            # bias
            mb = beta1 * mb + (1 - beta1) * db
            vb = beta2 * vb + (1 - beta2) * db * db
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

            # linear weights
            mW = beta1 * mW + (1 - beta1) * dW
            vW = beta2 * vW + (1 - beta2) * dW * dW
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

            # embeddings
            mE = beta1 * mE + (1 - beta1) * dE
            vE = beta2 * vE + (1 - beta2) * dE * dE
            mE_hat = mE / (1 - beta1 ** t)
            vE_hat = vE / (1 - beta2 ** t)
            E -= lr * mE_hat / (np.sqrt(vE_hat) + eps)

        # Validation
        if X_val is not None:
            val_acc = evaluate_fm(X_val, y_val, E, W, b)
            if val_acc > best_acc:
                best_acc = val_acc
                best_params = (E.copy(), W.copy(), b)

    if best_params is not None:
        return best_params, best_acc
    return (E, W, b), evaluate_fm(X, y, E, W, b)


def evaluate_fm(X, y, E, W, b):
    n, d = X.shape
    linear = np.full(n, b, dtype=np.float32)
    S = np.zeros((n, E.shape[2]), dtype=np.float32)
    S2 = np.zeros_like(S)
    for f in range(d):
        v = X[:, f]
        linear += W[f, v]
        emb = E[f, v]
        S += emb
        S2 += emb * emb
    FM = 0.5 * np.sum(S * S - S2, axis=1)
    logit = linear + FM
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Grid search on tuning split
    best_config = None
    best_val_acc = -1.0
    best_params = None
    for i, (k, lr) in enumerate(CONFIGS):
        params, val_acc = train_fm(X_train, y_train, k, lr, L2, BATCH, TUNE_EPOCHS, SEED + i, X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_config = (k, lr)
            best_params = params
    k, lr = best_config
    E, W, b = best_params

    # Retrain on full data
    (E, W, b), _ = train_fm(X, y, k, lr, L2, BATCH, FINAL_EPOCHS, SEED + 100)

    # Write weights.bin
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D5442, d, k, C)
    # T[d][256][k+1] as flat float32: for each feature, each value, k embeddings then 1 linear weight
    T = np.zeros((d, 256, k + 1), dtype=np.float32)
    T[:, :, :k] = E
    T[:, :, k] = W
    out += T.astype("<f4").tobytes()
    out += np.array([b], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index (0 or 1).
 * Weights format: int32 magic=0x464D5442, d, k, C; float32 T[d][256][k+1]; float32 bias.
 * For each item: linear_sum = bias + sum_f W[f, x_f]; S = sum_f E[f, x_f]; S2 = sum_f E[f, x_f]^2;
 * FM = 0.5 * sum_u (S_u^2 - S2_u); logit = linear_sum + FM; predict 1 if logit>0 else 0. */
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
    if (C != 2 || d != 14 || k < 1 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (k + 1) + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float bias = T[d * 256 * (k + 1)];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *S = malloc(sizeof(float) * k);
    float *S2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float linear = bias;
        for (int u = 0; u < k; u++) { S[u] = 0.0f; S2[u] = 0.0f; }

        for (int f = 0; f < d; f++) {
            unsigned char v = xi[f];
            const float *row = T + ((long)f * 256 + v) * (k + 1);
            linear += row[k];                     // linear weight
            for (int u = 0; u < k; u++) {
                float e = row[u];
                S[u] += e;
                S2[u] += e * e;
            }
        }
        float fm = 0.0f;
        for (int u = 0; u < k; u++) fm += S[u] * S[u] - S2[u];
        fm *= 0.5f;
        float logit = linear + fm;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(S); free(S2);
    return 0;
}
```