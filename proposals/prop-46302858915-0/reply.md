```hypothesis
Family: label-fm (Factorization Machine with per-feature embeddings).
Why: Adult has 14 mixed ordinal/categorical features; pairwise interactions (e.g., education × occupation) are known to be predictive. A rank-K FM models all pairwise interactions with O(d·K) parameters and inference cost, capturing non-linearities that a linear model misses while staying far cheaper than a 2-layer MLP or GBDT.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the family does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exported weights: magic 0x464D4C31, d, K, C, bias, linear[d*256], emb[d*256*K] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Tuning grid (searched on last 20% of train.in in file order)
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.03, 0.1, 0.3]
L2_CHOICES = [1e-4, 1e-3]
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(linear, emb, bias, X, K):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # linear part
    lin = bias + np.sum(linear[np.arange(d), X.T], axis=0)  # (n,)
    # interaction part
    emb_sel = emb[np.arange(d), X.T]           # (d, n, K)
    S = emb_sel.sum(axis=0)                    # (n, K)
    Q = (emb_sel ** 2).sum(axis=0)             # (n, K)
    inter = 0.5 * np.sum(S * S - Q, axis=1)    # (n,)
    return lin + inter


def train_fm(X, y, K, lr, l2, rng, val_split=None):
    """Returns (linear, emb, bias) trained on (X,y). If val_split given, uses early stopping."""
    n, d = X.shape
    linear = np.zeros((d, 256), np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    best_val_loss = float('inf')
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            emb_sel = emb[np.arange(d), xb.T]          # (d, bsz, K)
            S = emb_sel.sum(axis=0)                    # (bsz, K)
            Q = (emb_sel ** 2).sum(axis=0)             # (bsz, K)
            inter = 0.5 * np.sum(S * S - Q, axis=1)    # (bsz,)
            lin = bias + np.sum(linear[np.arange(d), xb.T], axis=0)
            logits = lin + inter
            probs = 1.0 / (1.0 + np.exp(-logits))
            # gradients
            dL = (probs - yb).astype(np.float32)       # (bsz,)
            # bias
            g_b = dL.mean()
            # linear
            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], xb[:, j], dL)
            g_lin /= bsz
            g_lin += l2 * linear
            # emb
            g_emb = np.zeros_like(emb)
            for j in range(d):
                # dL[:,None] * (S - emb_sel[j])  -> (bsz, K)
                grad_emb_j = dL[:, None] * (S - emb_sel[j])
                np.add.at(g_emb[j], xb[:, j], grad_emb_j)
            g_emb /= bsz
            g_emb += l2 * emb

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # bias
            m_b = beta1 * m_b + (1 - beta1) * g_b
            v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_lin_hat / (np.sqrt(v_lin_hat) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            emb -= lr * m_emb_hat / (np.sqrt(v_emb_hat) + eps)

        # validation check
        if val_split is not None:
            vx, vy = val_split
            v_logits = fm_forward(linear, emb, bias, vx, K)
            v_probs = 1.0 / (1.0 + np.exp(-v_logits))
            v_loss = -np.mean(vy * np.log(v_probs + 1e-12) + (1 - vy) * np.log(1 - v_probs + 1e-12))
            if v_loss < best_val_loss - 1e-6:
                best_val_loss = v_loss
                best_params = (linear.copy(), emb.copy(), bias)
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break

    if best_params is not None:
        linear, emb, bias = best_params
    return linear, emb, bias


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # split: last 20% for tuning (validation)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_hp = None
    best_model = None

    for K in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                linear, emb, bias = train_fm(X_tr, y_tr, K, lr, l2, rng, val_split=(X_val, y_val))
                logits = fm_forward(linear, emb, bias, X_val, K)
                preds = (logits > 0).astype(np.int64)
                acc = (preds == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_hp = (K, lr, l2)
                    best_model = (linear.copy(), emb.copy(), bias)

    # retrain on full data with best hyperparameters
    K, lr, l2 = best_hp
    linear, emb, bias = train_fm(X, y, K, lr, l2, rng)

    # pack weights
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, K, C)
    out += np.float32(bias).tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * K; // magic+header + bias + linear + emb
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    float *Q = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = *bias;
        memset(S, 0, K * sizeof(float));
        memset(Q, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += linear[j * 256 + v];
            const float *e = emb + (j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = e[kk];
                S[kk] += val;
                Q[kk] += val * val;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += S[kk] * S[kk] - Q[kk];
        inter *= 0.5f;

        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(S); free(Q);
    return 0;
}
```