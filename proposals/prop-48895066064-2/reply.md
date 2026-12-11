```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which are known to excel on tabular data with high-cardinality categorical features. The adult dataset has 14 columns (mix of ordinal and categorical) where interactions (e.g., education × occupation) are predictive. An FM with embedding size K=8 adds only ~32K parameters, keeping inference at O(d·K) ≈ 112 FLOPs/item – far cheaper than GBDT/MLP. We expect dev accuracy >0.8524 (label-linear) and Ir/item <2000. Failure: accuracy ≤0.8524 or Ir/item ≥2325 (label-mlp16 cost).
```

```python
"""Factorization Machine for tabular label tasks (binary classification).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (file order), then trained on all train.
Weights format: magic 0x464D31, int32 d, K, C; float32 bias, linear[d][256], emb[d][256][K]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03, 0.1]
L2_CHOICES = [1e-4, 1e-3, 1e-2]
MAX_EPOCHS = 30
BATCH = 256
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(Xb, bias, linear, emb, K):
    """Xb: (B, d) uint8 -> logits (B,)"""
    B, d = Xb.shape
    logits = np.full(B, bias, dtype=np.float32)
    # linear part
    for j in range(d):
        logits += linear[j, Xb[:, j]]
    # FM interaction part
    emb_sum = np.zeros((B, K), dtype=np.float32)
    emb_sq_sum = np.zeros((B, K), dtype=np.float32)
    for j in range(d):
        e = emb[j, Xb[:, j], :]          # (B, K)
        emb_sum += e
        emb_sq_sum += e * e
    inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
    logits += inter
    return logits

def bce_grad(logits, y):
    """Return gradient of BCE loss w.r.t logits (stable)."""
    # loss = log(1+exp(-logit)) + (1-y)*logit  ? Actually standard: max(logit,0)-logit*y+log(1+exp(-|logit|))
    # grad = sigmoid(logit) - y
    z = np.maximum(-logits, 0)
    log_exp = np.log1p(np.exp(-np.abs(logits)))
    sigmoid = 1 / (1 + np.exp(-logits))
    return sigmoid - y

def train_fm(X_tr, y_tr, X_val, y_val, K, lr, l2, rng):
    n, d = X_tr.shape
    # init parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = np.zeros((d, 256, K), dtype=np.float32)
    # Xavier init for embeddings
    scale = math.sqrt(6.0 / (256 + K))
    emb = (rng.uniform(-scale, scale, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # shuffle training data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            B = len(yb)

            # forward
            logits = fm_forward(Xb, bias, linear, emb, K)
            g = bce_grad(logits, yb)          # (B,)

            # gradients
            dbias = g.mean()
            dlin = np.zeros_like(linear)
            demb = np.zeros_like(emb)

            # linear gradients
            for j in range(d):
                vals = Xb[:, j]
                np.add.at(dlin[j], vals, g)
            dlin /= B
            dlin += l2 * linear

            # embedding gradients
            # compute emb_sum for this batch
            emb_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                emb_sum += emb[j, Xb[:, j], :]
            for j in range(d):
                vals = Xb[:, j]
                ev = emb[j, vals, :]                 # (B, K)
                # g[:, None] * (emb_sum - ev)
                grad = (g[:, None] * (emb_sum - ev)) / B
                np.add.at(demb[j], vals, grad)
            demb += l2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= lr * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * dlin
            v_lin = beta2 * v_lin + (1 - beta2) * dlin * dlin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_hat / (np.sqrt(v_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * demb * demb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        val_logits = fm_forward(X_val, bias, linear, emb, K)
        val_pred = (val_logits > 0).astype(np.int64)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = (bias.copy(), linear.copy(), emb.copy())

    # return best parameters and the epoch they were achieved
    return best_params, best_epoch

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "Only binary classification supported"

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    split = int(0.8 * n)                     # last 20% for tuning (file order)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Grid search on tuning split
    best_overall_acc = -1.0
    best_hparams = None
    best_model = None
    best_epoch = 0

    for K in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                # Use a fixed seed per configuration for reproducibility
                cfg_seed = hash((K, lr, l2)) & 0xFFFFFFFF
                cfg_rng = np.random.default_rng(cfg_seed)
                params, epoch = train_fm(X_tr, y_tr, X_val, y_val, K, lr, l2, cfg_rng)
                bias, linear, emb = params
                val_logits = fm_forward(X_val, bias, linear, emb, K)
                val_acc = ((val_logits > 0) == y_val).mean()
                if val_acc > best_overall_acc:
                    best_overall_acc = val_acc
                    best_hparams = (K, lr, l2)
                    best_model = params
                    best_epoch = epoch

    K, lr, l2 = best_hparams
    print(f"Best hparams: K={K}, lr={lr}, l2={l2}, epoch={best_epoch}, val_acc={best_overall_acc:.4f}", file=sys.stderr)

    # Retrain on full training set with best hparams for best_epoch epochs
    full_rng = np.random.default_rng(SEED)
    bias, linear, emb = best_model
    # Re-initialize Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(1, best_epoch + 1):
        order = full_rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            B = len(yb)

            logits = fm_forward(Xb, bias, linear, emb, K)
            g = bce_grad(logits, yb)

            dbias = g.mean()
            dlin = np.zeros_like(linear)
            demb = np.zeros_like(emb)

            for j in range(d):
                vals = Xb[:, j]
                np.add.at(dlin[j], vals, g)
            dlin /= B
            dlin += l2 * linear

            emb_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                emb_sum += emb[j, Xb[:, j], :]
            for j in range(d):
                vals = Xb[:, j]
                ev = emb[j, vals, :]
                grad = (g[:, None] * (emb_sum - ev)) / B
                np.add.at(demb[j], vals, grad)
            demb += l2 * emb

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= lr * m_hat / (np.sqrt(v_hat) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * dlin
            v_lin = beta2 * v_lin + (1 - beta2) * dlin * dlin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_hat / (np.sqrt(v_hat) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * demb * demb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d from weights). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0 || d > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * K);
    float *emb_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = *bias;
        // linear part
        for (int j = 0; j < d; j++) logit += linear[(long)j * 256 + xi[j]];

        // FM interaction part
        memset(emb_sum, 0, K * sizeof(float));
        memset(emb_sq_sum, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = e[kk];
                emb_sum[kk] += v;
                emb_sq_sum[kk] += v * v;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += emb_sum[kk] * emb_sum[kk] - emb_sq_sum[kk];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(emb_sum); free(emb_sq_sum);
    return 0;
}
```