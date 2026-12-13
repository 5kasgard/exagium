```hypothesis
Propose a class-specific Factorization Machine (label-fm) with low-rank pairwise interactions.
Adult income classification benefits from feature interactions (e.g., education × occupation).
A linear model cannot capture these; FM adds a shared interaction term per class via embeddings.
We use k=8 embedding dimension, class-specific linear and interaction terms, trained with Adam.
If dev accuracy does not exceed label-linear (0.8524), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after a quick tuning on the last 20% of train.in)
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def tune_split(X, y):
    n = X.shape[0]
    cut = int(n * (1 - TUNE_FRAC))
    return X[:cut], y[:cut], X[cut:], y[cut:]

def init_params(d, K, C, rng):
    # E[c][j] : (256, K) for class c, feature j
    # L[c][j] : (256,) for class c, feature j
    # bias[c] : scalar
    E = [ [ rng.normal(0, 0.01, (256, K)).astype(np.float32) for _ in range(d) ] for _ in range(C) ]
    L = [ [ np.zeros(256, np.float32) for _ in range(d) ] for _ in range(C) ]
    bias = np.zeros(C, np.float32)
    return E, L, bias

def forward(X, E, L, bias):
    n, d = X.shape
    C = len(E)
    logits = np.zeros((n, C), np.float32)
    for c in range(C):
        sum_emb = np.zeros((n, K), np.float32)
        sum_emb_sq = np.zeros((n, K), np.float32)
        linear = np.zeros(n, np.float32)
        for j in range(d):
            idx = X[:, j]
            emb = E[c][j][idx]          # (n, K)
            sum_emb += emb
            sum_emb_sq += emb * emb
            linear += L[c][j][idx]
        interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
        logits[:, c] = bias[c] + linear + interaction
    return logits

def loss_and_grad(X, y, E, L, bias):
    n, d = X.shape
    C = len(E)
    logits = forward(X, E, L, bias)
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # cross-entropy
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    # gradient wrt logits
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # gradients for each class
    dE = [ [ np.zeros_like(E[c][j]) for j in range(d) ] for c in range(C) ]
    dL = [ [ np.zeros_like(L[c][j]) for j in range(d) ] for c in range(C) ]
    dbias = np.zeros(C, np.float32)
    for c in range(C):
        dc = dlogits[:, c]                 # (n,)
        dbias[c] = dc.sum()
        # linear gradients
        for j in range(d):
            idx = X[:, j]
            np.add.at(dL[c][j], idx, dc)
        # interaction gradients
        # recompute sum_emb and sum_emb_sq for this class
        sum_emb = np.zeros((n, K), np.float32)
        for j in range(d):
            sum_emb += E[c][j][X[:, j]]
        # d_interaction / d_emb_j = sum_emb - emb_j
        for j in range(d):
            idx = X[:, j]
            emb_j = E[c][j][idx]           # (n, K)
            grad_emb = (sum_emb - emb_j) * dc[:, None]   # (n, K)
            np.add.at(dE[c][j], idx, grad_emb)
    return loss, dE, dL, dbias

def train_model(X, y, d, K, C, rng, epochs, batch, lr, l2):
    E, L, bias = init_params(d, K, C, rng)
    # Adam state
    mE = [ [ np.zeros_like(E[c][j]) for j in range(d) ] for c in range(C) ]
    vE = [ [ np.zeros_like(E[c][j]) for j in range(d) ] for c in range(C) ]
    mL = [ [ np.zeros_like(L[c][j]) for j in range(d) ] for c in range(C) ]
    vL = [ [ np.zeros_like(L[c][j]) for j in range(d) ] for c in range(C) ]
    mbias = np.zeros(C, np.float32)
    vbias = np.zeros(C, np.float32)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            Xb, yb = X[idx], y[idx]
            loss, dE, dL, dbias = loss_and_grad(Xb, yb, E, L, bias)
            t += 1
            # add L2 regularization
            for c in range(C):
                for j in range(d):
                    dE[c][j] += l2 * E[c][j]
                    dL[c][j] += l2 * L[c][j]
                dbias[c] += l2 * bias[c]
            # Adam updates
            for c in range(C):
                for j in range(d):
                    mE[c][j] = beta1 * mE[c][j] + (1-beta1) * dE[c][j]
                    vE[c][j] = beta2 * vE[c][j] + (1-beta2) * dE[c][j] * dE[c][j]
                    m_hat = mE[c][j] / (1 - beta1**t)
                    v_hat = vE[c][j] / (1 - beta2**t)
                    E[c][j] -= lr * m_hat / (np.sqrt(v_hat) + eps)

                    mL[c][j] = beta1 * mL[c][j] + (1-beta1) * dL[c][j]
                    vL[c][j] = beta2 * vL[c][j] + (1-beta2) * dL[c][j] * dL[c][j]
                    m_hat = mL[c][j] / (1 - beta1**t)
                    v_hat = vL[c][j] / (1 - beta2**t)
                    L[c][j] -= lr * m_hat / (np.sqrt(v_hat) + eps)
                mbias[c] = beta1 * mbias[c] + (1-beta1) * dbias[c]
                vbias[c] = beta2 * vbias[c] + (1-beta2) * dbias[c] * dbias[c]
                m_hat = mbias[c] / (1 - beta1**t)
                v_hat = vbias[c] / (1 - beta2**t)
                bias[c] -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return E, L, bias

def evaluate(X, y, E, L, bias):
    logits = forward(X, E, L, bias)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Split for tuning
    X_tr, y_tr, X_val, y_val = tune_split(X, y)

    # Simple grid search (in practice we'd do more, but keep it fast)
    best_acc = -1
    best_params = None
    for K_try in (4, 8, 16):
        for LR_try in (0.01, 0.03):
            E, L, bias = train_model(X_tr, y_tr, d, K_try, C, rng, epochs=30, batch=BATCH, lr=LR_try, l2=L2)
            acc = evaluate(X_val, y_val, E, L, bias)
            if acc > best_acc:
                best_acc = acc
                best_params = (K_try, LR_try)
    K_best, LR_best = best_params

    # Retrain on full data
    E, L, bias = train_model(X, y, d, K_best, C, rng, epochs=MAX_EPOCHS, batch=BATCH, lr=LR_best, l2=L2)

    # Save weights
    # Format: magic, d, K, C, then for each class: E (d*256*K), L (d*256), then bias (C)
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K_best, C)
    for c in range(C):
        for j in range(d):
            out += E[c][j].astype("<f4").tobytes()
        for j in range(d):
            out += L[c][j].astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header values\n"); return 3; }
    size_t expected = 16 + 4 * ( (size_t)C * ( (size_t)d * 256 * (K + 1) ) + C );
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    // E[c][j][v][k]
    const float *E[2][14];
    for (int c = 0; c < C; c++) {
        for (int j = 0; j < d; j++) {
            E[c][j] = p;
            p += 256 * K;
        }
    }
    // L[c][j][v]
    const float *L[2][14];
    for (int c = 0; c < C; c++) {
        for (int j = 0; j < d; j++) {
            L[c][j] = p;
            p += 256;
        }
    }
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logits[2] = {bias[0], bias[1]};
        // For each class
        for (int c = 0; c < C; c++) {
            float sum_emb[64] = {0};
            float sum_emb_sq[64] = {0};
            for (int j = 0; j < d; j++) {
                const float *emb = E[c][j] + (size_t)xi[j] * K;
                for (int kk = 0; kk < K; kk++) {
                    float v = emb[kk];
                    sum_emb[kk] += v;
                    sum_emb_sq[kk] += v * v;
                }
                logits[c] += L[c][j][xi[j]];
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += sum_emb[kk] * sum_emb[kk] - sum_emb_sq[kk];
            logits[c] += 0.5f * inter;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```