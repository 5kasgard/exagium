```hypothesis
We propose label-fm: a Factorization Machine with per-feature-value embeddings. FM captures pairwise feature interactions via low-rank dot products, which is ideal for tabular data with mixed categorical/ordinal features. It should exceed GBDT's 0.8664 dev accuracy (or match it with far lower inference cost) because FM models interactions explicitly with O(d·K) operations (d=14, K=8) and adds only ~32K parameters. If dev accuracy ≤ 0.8664 or instructions/item ≥ 7570, the hypothesis fails.
```
```python
"""Factorization Machine for tabular classification (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid (tuned on last 20% of train.in)
GRID = [
    {"K": 4, "lr": 1e-3, "L2": 1e-4, "epochs": 15},
    {"K": 4, "lr": 3e-3, "L2": 1e-4, "epochs": 15},
    {"K": 8, "lr": 1e-3, "L2": 1e-4, "epochs": 15},
    {"K": 8, "lr": 3e-3, "L2": 1e-4, "epochs": 15},
    {"K": 12, "lr": 1e-3, "L2": 1e-4, "epochs": 15},
    {"K": 12, "lr": 3e-3, "L2": 1e-4, "epochs": 15},
    {"K": 4, "lr": 1e-3, "L2": 1e-4, "epochs": 25},
    {"K": 4, "lr": 3e-3, "L2": 1e-4, "epochs": 25},
    {"K": 8, "lr": 1e-3, "L2": 1e-4, "epochs": 25},
    {"K": 8, "lr": 3e-3, "L2": 1e-4, "epochs": 25},
    {"K": 12, "lr": 1e-3, "L2": 1e-4, "epochs": 25},
    {"K": 12, "lr": 3e-3, "L2": 1e-4, "epochs": 25},
]
BATCH = 256
SEED = 1
MAGIC = 0x464D5442  # "FMTB"
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, K, seed):
    rng = np.random.default_rng(seed)
    w0 = np.float32(0.0)
    W_lin = (rng.standard_normal((d, 256), dtype=np.float32) * 0.01)
    Emb = (rng.standard_normal((d, 256, K), dtype=np.float32) * 0.01)
    return w0, W_lin, Emb


def forward_batch(X_batch, w0, W_lin, Emb, K):
    """X_batch: (B, d) uint8 -> logits (B,), emb_vals (B, d, K), lin_vals (B, d)"""
    B, d = X_batch.shape
    # Linear part
    lin_vals = W_lin[np.arange(d), X_batch.T].T  # (B, d)
    lin_sum = lin_vals.sum(axis=1)               # (B,)
    # Embeddings
    emb_vals = Emb[np.arange(d), X_batch.T].transpose(1, 0, 2)  # (B, d, K)
    sum_e = emb_vals.sum(axis=1)                 # (B, K)
    sum_e_sq = (emb_vals ** 2).sum(axis=1)       # (B, K)
    interaction = 0.5 * ((sum_e ** 2 - sum_e_sq).sum(axis=1))   # (B,)
    logits = w0 + lin_sum + interaction
    return logits, emb_vals, lin_vals


def loss_and_grad(X_batch, y_batch, w0, W_lin, Emb, K, L2):
    """Returns loss, grad_w0, grad_W_lin, grad_Emb"""
    B, d = X_batch.shape
    logits, emb_vals, _ = forward_batch(X_batch, w0, W_lin, Emb, K)
    # Stable logistic loss (y in {0,1})
    max_logits = np.maximum(logits, 0)
    log_exp = np.log1p(np.exp(-np.abs(logits)))
    loss = (max_logits - logits * y_batch + log_exp).mean()
    # Gradient of loss w.r.t logits
    sig = np.where(logits >= 0, 1 / (1 + np.exp(-logits)), np.exp(logits) / (1 + np.exp(logits)))
    dlogit = (sig - y_batch) / B  # (B,)
    # Gradients
    grad_w0 = dlogit.sum() + L2 * w0
    grad_W_lin = np.zeros_like(W_lin)
    grad_Emb = np.zeros_like(Emb)
    # Linear gradients
    for j in range(d):
        np.add.at(grad_W_lin[j], X_batch[:, j], dlogit)
    grad_W_lin += L2 * W_lin
    # Embedding gradients
    sum_e = emb_vals.sum(axis=1)  # (B, K)
    for j in range(d):
        diff = sum_e - emb_vals[:, j, :]  # (B, K)
        g = dlogit[:, None] * diff        # (B, K)
        np.add.at(grad_Emb[j], X_batch[:, j], g)
    grad_Emb += L2 * Emb
    return loss, grad_w0, grad_W_lin, grad_Emb


def train_config(X_train, y_train, X_val, y_val, cfg, seed):
    d = X_train.shape[1]
    K = cfg["K"]
    lr = cfg["lr"]
    L2 = cfg["L2"]
    epochs = cfg["epochs"]
    w0, W_lin, Emb = init_params(d, K, seed)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_E = np.zeros_like(Emb); v_E = np.zeros_like(Emb)
    t = 0
    n = len(X_train)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, gw0, gW, gE = loss_and_grad(Xb, yb, w0, W_lin, Emb, K, L2)
            t += 1
            # Adam updates
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * gw0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * gw0 * gw0
            m_W = BETA1 * m_W + (1 - BETA1) * gW
            v_W = BETA2 * v_W + (1 - BETA2) * gW * gW
            m_E = BETA1 * m_E + (1 - BETA1) * gE
            v_E = BETA2 * v_E + (1 - BETA2) * gE * gE
            m_w0_hat = m_w0 / (1 - BETA1 ** t)
            v_w0_hat = v_w0 / (1 - BETA2 ** t)
            m_W_hat = m_W / (1 - BETA1 ** t)
            v_W_hat = v_W / (1 - BETA2 ** t)
            m_E_hat = m_E / (1 - BETA1 ** t)
            v_E_hat = v_E / (1 - BETA2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + EPS)
            W_lin -= lr * m_W_hat / (np.sqrt(v_W_hat) + EPS)
            Emb -= lr * m_E_hat / (np.sqrt(v_E_hat) + EPS)
    # Validation accuracy
    val_logits, _, _ = forward_batch(X_val, w0, W_lin, Emb, K)
    val_pred = (val_logits > 0).astype(np.int64)
    val_acc = (val_pred == y_val).mean()
    return val_acc, (w0, W_lin, Emb)


def evaluate(X, y, w0, W_lin, Emb, K):
    logits, _, _ = forward_batch(X, w0, W_lin, Emb, K)
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Grid search on tuning split
    best_acc = -1.0
    best_cfg = None
    best_params = None
    for i, cfg in enumerate(GRID):
        seed = SEED + i + 1
        acc, params = train_config(X_tr, y_tr, X_val, y_val, cfg, seed)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
    print(f"Best config: {best_cfg}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    w0, W_lin, Emb = init_params(d, best_cfg["K"], SEED)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_E = np.zeros_like(Emb); v_E = np.zeros_like(Emb)
    t = 0
    rng = np.random.default_rng(SEED)
    for _ in range(best_cfg["epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            loss, gw0, gW, gE = loss_and_grad(Xb, yb, w0, W_lin, Emb, best_cfg["K"], best_cfg["L2"])
            t += 1
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * gw0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * gw0 * gw0
            m_W = BETA1 * m_W + (1 - BETA1) * gW
            v_W = BETA2 * v_W + (1 - BETA2) * gW * gW
            m_E = BETA1 * m_E + (1 - BETA1) * gE
            v_E = BETA2 * v_E + (1 - BETA2) * gE * gE
            m_w0_hat = m_w0 / (1 - BETA1 ** t)
            v_w0_hat = v_w0 / (1 - BETA2 ** t)
            m_W_hat = m_W / (1 - BETA1 ** t)
            v_W_hat = v_W / (1 - BETA2 ** t)
            m_E_hat = m_E / (1 - BETA1 ** t)
            v_E_hat = v_E / (1 - BETA2 ** t)
            w0 -= best_cfg["lr"] * m_w0_hat / (np.sqrt(v_w0_hat) + EPS)
            W_lin -= best_cfg["lr"] * m_W_hat / (np.sqrt(v_W_hat) + EPS)
            Emb -= best_cfg["lr"] * m_E_hat / (np.sqrt(v_E_hat) + EPS)

    # Save weights
    K = best_cfg["K"]
    out = struct.pack("<Iiii", MAGIC, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += Emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label-fm: ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x464D5442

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != MAGIC) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t K = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (d <= 0 || K <= 0 || C != 2) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w0 = (const float*)(wb + 16);
    const float *W_lin = (const float*)(wb + 20);
    const float *Emb = (const float*)(wb + 20 + (size_t)d * 256 * 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = *w0;
        float sum_e[128];  // K <= 128 (we use up to 12)
        float sum_e_sq[128];
        for (int kk = 0; kk < K; kk++) { sum_e[kk] = 0.0f; sum_e_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            logit += W_lin[(size_t)j * 256 + v];
            const float *emb = Emb + ((size_t)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float e = emb[kk];
                sum_e[kk] += e;
                sum_e_sq[kk] += e * e;
            }
        }
        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += 0.5f * (sum_e[kk] * sum_e[kk] - sum_e_sq[kk]);
        }
        logit += interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```