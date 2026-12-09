```hypothesis
Factorization Machine (FM) with low-rank pairwise interactions captures feature crosses that the linear model misses, boosting accuracy on tabular data with mixed ordinal/categorical features. The FM computes a single logit with O(d·K) inference cost (K=8), keeping CPU low. If dev accuracy does not exceed 0.855, the interactions are not adding value for this dataset.
```

```python
"""Factorization Machine for tabular classification (binary).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exports weights: magic 0x464D3132, d, K, C=1; float32 bias, linear[d][256], embed[d][256][K]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
GRID = {
    "K": [4, 8, 16],
    "lr": [0.03, 0.1, 0.3],
    "l2": [1e-4, 1e-3, 1e-2],
    "epochs": [10, 20, 30],
}
SEED = 1
BATCH = 256
SAMPLES = 600000  # same sample budget as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, linear, embed, K):
    """X: (n, d) uint8. Returns logits (n,)"""
    n, d = X.shape
    # linear part
    lin = np.zeros(n, dtype=np.float32)
    for j in range(d):
        lin += linear[j, X[:, j]]
    lin += bias
    # interaction part: 0.5 * sum_k ( (sum_i v_ik)^2 - sum_i v_ik^2 )
    inter = np.zeros(n, dtype=np.float32)
    for k in range(K):
        sum_v = np.zeros(n, dtype=np.float32)
        sum_v2 = np.zeros(n, dtype=np.float32)
        for j in range(d):
            v = embed[j, X[:, j], k]
            sum_v += v
            sum_v2 += v * v
        inter += 0.5 * (sum_v * sum_v - sum_v2)
    return lin + inter


def train_fm(X_tr, y_tr, X_val, y_val, K, lr, l2, max_epochs, rng):
    n, d = X_tr.shape
    # init parameters
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    steps_per_epoch = max(1, math.ceil(n / BATCH))
    total_steps = min(max_epochs * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    for step in range(total_steps):
        t += 1
        idx = rng.integers(0, n, size=BATCH)
        xb = X_tr[idx]
        yb = y_tr[idx].astype(np.float32)
        # forward
        logits = fm_forward(xb, bias, linear, embed, K)
        # logistic loss gradient
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = (p - yb).astype(np.float32)  # (B,)
        # gradients
        g_bias = grad.mean()
        g_lin = np.zeros_like(linear)
        g_emb = np.zeros_like(embed)
        for j in range(d):
            xj = xb[:, j]
            # linear gradient
            for v in range(256):
                mask = (xj == v)
                if mask.any():
                    g_lin[j, v] = grad[mask].mean()
            # embedding gradient
            for k in range(K):
                # compute sum_v for each example in batch
                sum_v = np.zeros(BATCH, dtype=np.float32)
                for jj in range(d):
                    sum_v += embed[jj, xb[:, jj], k]
                for v in range(256):
                    mask = (xj == v)
                    if mask.any():
                        # derivative of 0.5*(sum_v^2 - sum_v2) w.r.t embed[j,v,k] = sum_v - embed[j,v,k]
                        g_emb[j, v, k] = (grad[mask] * (sum_v[mask] - embed[j, v, k])).mean()
        # L2 regularization
        g_bias += l2 * bias
        g_lin += l2 * linear
        g_emb += l2 * embed
        # Adam update
        def adam_update(param, m, v, g):
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * (g * g)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)
            return param, m, v
        bias, m_bias, v_bias = adam_update(bias, m_bias, v_bias, g_bias)
        linear, m_lin, v_lin = adam_update(linear, m_lin, v_lin, g_lin)
        embed, m_emb, v_emb = adam_update(embed, m_emb, v_emb, g_emb)
        # validation check at epoch boundaries
        if (step + 1) % steps_per_epoch == 0:
            val_logits = fm_forward(X_val, bias, linear, embed, K)
            val_pred = (val_logits > 0).astype(np.int64)
            val_acc = (val_pred == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = (step + 1) // steps_per_epoch
                best_params = (bias.copy(), linear.copy(), embed.copy())
    # if no improvement, use last
    if best_params is None:
        best_params = (bias, linear, embed)
        best_epoch = max_epochs
    return best_params, best_epoch, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X.shape[0]
    # split: last 20% for tuning (file order)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1.0
    best_cfg = None
    best_epoch = 0
    # grid search
    for K in GRID["K"]:
        for lr in GRID["lr"]:
            for l2 in GRID["l2"]:
                for epochs in GRID["epochs"]:
                    cfg = (K, lr, l2, epochs)
                    params, epoch, val_acc = train_fm(X_tr, y_tr, X_val, y_val, K, lr, l2, epochs, rng)
                    if val_acc > best_score:
                        best_score = val_acc
                        best_overall = params
                        best_cfg = cfg
                        best_epoch = epoch
    print(f"Best cfg: K={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, epochs={best_cfg[3]}, val_acc={best_score:.4f}, best_epoch={best_epoch}", file=sys.stderr)
    # retrain on full data with best config for best_epoch epochs
    K, lr, l2, _ = best_cfg
    rng_full = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params, _, _ = train_fm(X, y, X[:1], y[:1], K, lr, l2, best_epoch, rng_full)  # dummy val, we just run epochs
    bias, linear, embed = final_params
    # write weights.bin
    magic = 0x464D3132  # "FM12"
    C = 1  # binary logit
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8 per feature). Output: one byte class (0/1).
 * Weights format: magic(0x464D3132), d, K, C=1; float32 bias, linear[d][256], embed[d][256][K] */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = *p++;                     // bias
    const float *linear = p; p += (long)d * 256;
    const float *embed = p;                // [d][256][K]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = bias;
        // linear part
        for (int j = 0; j < d; j++) logit += linear[(long)j * 256 + xi[j]];
        // interaction part
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = e[kk];
                sum_v[kk] += v;
                sum_v2[kk] += v * v;
            }
        }
        for (int kk = 0; kk < K; kk++) logit += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v2[kk]);
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```