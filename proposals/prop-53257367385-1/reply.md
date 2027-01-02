```hypothesis
Factorization Machine (FM) with 8-dimensional embeddings per feature-value pair, trained via Adam on the 255-bin ordinal and categorical features. FMs capture pairwise interactions efficiently (O(d·k) per item) and are known to excel on the Adult dataset. The model adds a global bias, linear weights per feature value, and a factorized interaction term. If dev accuracy ≤ 0.8664 (label-gbdt) or instructions/item ≥ 1500, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Encodes each of the 14 features as 256 categories (255=unseen). Learns:
  w0 (global bias), linear weights L[j][v], embeddings E[j][v][k] (k=8).
Loss: binary cross-entropy. Optimizer: Adam (lr=3e-3, L2=1e-4).
Weights file: magic 0x464D0001, int32 d, k, C; float32 w0, L[d*256], E[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 100
EMB_DIM = 8
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_logits(X, w0, L, E, d, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n = X.shape[0]
    logits = np.full(n, w0, dtype=np.float32)
    # linear part
    for j in range(d):
        logits += L[j, X[:, j]]
    # FM interaction: 0.5 * ( (sum E)^2 - sum E^2 )
    sum_emb = np.zeros((n, k), dtype=np.float32)
    sum_emb_sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        emb = E[j, X[:, j], :]          # (n, k)
        sum_emb += emb
        sum_emb_sq += emb * emb
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    logits += inter
    return logits

def train_split(X, y, val_frac=0.2):
    n = X.shape[0]
    split = int(n * (1 - val_frac))
    return X[:split], y[:split], X[split:], y[split:]

def evaluate(X, y, w0, L, E, d, k):
    logits = compute_logits(X, w0, L, E, d, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split for tuning (last 20% in file order)
    X_tr, y_tr, X_val, y_val = train_split(X, y, 0.2)

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    w0 = 0.0
    L = np.zeros((d, 256), dtype=np.float32)
    E = rng.normal(0.0, 0.01, size=(d, 256, EMB_DIM)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_L, v_L = np.zeros_like(L), np.zeros_like(L)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    best_val_acc = -1.0
    best_params = None
    patience_counter = 0

    n_tr = X_tr.shape[0]
    steps_per_epoch = math.ceil(n_tr / BATCH)
    max_steps = MAX_EPOCHS * steps_per_epoch

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bs = len(yb)

            # Forward
            logits = np.full(bs, w0, dtype=np.float32)
            for j in range(d):
                logits += L[j, xb[:, j]]

            sum_emb = np.zeros((bs, EMB_DIM), dtype=np.float32)
            sum_emb_sq = np.zeros((bs, EMB_DIM), dtype=np.float32)
            for j in range(d):
                emb = E[j, xb[:, j], :]
                sum_emb += emb
                sum_emb_sq += emb * emb
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            logits += inter

            # Loss gradient (binary cross-entropy)
            p = sigmoid(logits)
            grad_logit = (p - yb).astype(np.float32) / bs

            # Gradients
            gw0 = np.sum(grad_logit)
            gL = np.zeros_like(L)
            gE = np.zeros_like(E)

            # Linear gradients
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gL[j], vals, grad_logit)

            # FM gradients
            # d(inter)/dE_jv = (sum_emb - E_jv) * grad_logit
            for j in range(d):
                vals = xb[:, j]
                emb_j = E[j, vals, :]          # (bs, k)
                # diff = (sum_emb - emb_j) * grad_logit[:, None]
                diff = (sum_emb - emb_j) * grad_logit[:, None]
                np.add.at(gE[j], vals, diff)

            # L2 regularization
            gL += L2 * L
            gE += L2 * E

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # L
            m_L = beta1 * m_L + (1 - beta1) * gL
            v_L = beta2 * v_L + (1 - beta2) * gL * gL
            m_L_hat = m_L / (1 - beta1 ** t)
            v_L_hat = v_L / (1 - beta2 ** t)
            L -= LR * m_L_hat / (np.sqrt(v_L_hat) + eps)

            # E
            m_E = beta1 * m_E + (1 - beta1) * gE
            v_E = beta2 * v_E + (1 - beta2) * gE * gE
            m_E_hat = m_E / (1 - beta1 ** t)
            v_E_hat = v_E / (1 - beta2 ** t)
            E -= LR * m_E_hat / (np.sqrt(v_E_hat) + eps)

        # Validation
        val_acc = evaluate(X_val, y_val, w0, L, E, d, EMB_DIM)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), L.copy(), E.copy())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full data with best early-stopped parameters (or continue from best)
    w0, L, E = best_params
    # Reset Adam state for full training
    m_w0, v_w0 = 0.0, 0.0
    m_L, v_L = np.zeros_like(L), np.zeros_like(L)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)
    t = 0

    n_full = X.shape[0]
    steps_per_epoch = math.ceil(n_full / BATCH)
    # Train for a few more epochs (fixed 10) on full data
    for epoch in range(10):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            logits = np.full(bs, w0, dtype=np.float32)
            for j in range(d):
                logits += L[j, xb[:, j]]

            sum_emb = np.zeros((bs, EMB_DIM), dtype=np.float32)
            sum_emb_sq = np.zeros((bs, EMB_DIM), dtype=np.float32)
            for j in range(d):
                emb = E[j, xb[:, j], :]
                sum_emb += emb
                sum_emb_sq += emb * emb
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            logits += inter

            p = sigmoid(logits)
            grad_logit = (p - yb).astype(np.float32) / bs

            gw0 = np.sum(grad_logit)
            gL = np.zeros_like(L)
            gE = np.zeros_like(E)

            for j in range(d):
                vals = xb[:, j]
                np.add.at(gL[j], vals, grad_logit)

            for j in range(d):
                vals = xb[:, j]
                emb_j = E[j, vals, :]
                diff = (sum_emb - emb_j) * grad_logit[:, None]
                np.add.at(gE[j], vals, diff)

            gL += L2 * L
            gE += L2 * E

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            m_L = beta1 * m_L + (1 - beta1) * gL
            v_L = beta2 * v_L + (1 - beta2) * gL * gL
            m_L_hat = m_L / (1 - beta1 ** t)
            v_L_hat = v_L / (1 - beta2 ** t)
            L -= LR * m_L_hat / (np.sqrt(v_L_hat) + eps)

            m_E = beta1 * m_E + (1 - beta1) * gE
            v_E = beta2 * v_E + (1 - beta2) * gE * gE
            m_E_hat = m_E / (1 - beta1 ** t)
            v_E_hat = v_E / (1 - beta2 ** t)
            E -= LR * m_E_hat / (np.sqrt(v_E_hat) + eps)

    # Write weights.bin
    # Magic: 0x464D0001 (FM01)
    # int32: d, k, C
    # float32: w0
    # float32: L[d*256]
    # float32: E[d*256*k]
    out = struct.pack("<4i", 0x464D0001, d, EMB_DIM, C)
    out += struct.pack("<f", w0)
    out += L.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x464D0001, int32 d, k, C; float32 w0, L[d*256], E[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *L = p + 1;
    const float *E = L + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float logit = w0;
        // linear part
        for (int j = 0; j < d; j++) logit += L[j * 256 + xi[j]];

        // FM interaction
        float sum_emb[8] = {0};
        float sum_emb_sq[8] = {0};
        for (int j = 0; j < d; j++) {
            const float *emb = E + (j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float e = emb[f];
                sum_emb[f] += e;
                sum_emb_sq[f] += e * e;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```