```hypothesis
Family: label-fm (Factorization Machine for tabular byte features).
Why: Adult income prediction benefits from feature interactions (e.g., education × occupation). A degree-2 FM captures all pairwise interactions with O(d·k) parameters and O(d·k) inference cost, where k is the factor dimension. With k=4–8 it should exceed linear accuracy while staying faster than MLP.
Failure signal: dev accuracy ≤ label-linear (0.8524) or inference cost ≥ label-mlp16 (2325 Ir/item).
```
```python
"""Factorization Machine for tabular byte features (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib + numpy only.
Encodes each of the 14 bytes as a categorical feature with 256 values (0..255).
Learns per-feature linear weights (256 per feature) and per-feature embeddings (256 × k).
Binary classification with sigmoid + BCE. Adam optimizer.
Hyperparameters (k, lr) chosen on last 20% of train.in (file order), then retrained on all train.
Weights format (little-endian):
  int32 magic=0x464D4C42, d, k, C=2; float32 bias;
  float32 linear[d][256]; float32 embed[d][256][k].
"""
import json, math, struct, sys

import numpy as np

# Tuning grid
K_CHOICES = [2, 4, 8, 16]
LR_CHOICES = [1e-3, 3e-3, 1e-2]
SEED = 1
BATCH = 256
EPOCHS_TUNE = 30
EPOCHS_FULL = 60
L2 = 1e-5
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, linear, embed, bias, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # linear part
    lin = bias + np.sum(linear[np.arange(d), X], axis=1)  # (n,)
    # interaction part: 0.5 * ( (sum_v)^2 - sum(v^2) )
    # embed shape: (d, 256, k) -> for each sample, gather embeddings for each feature
    emb = embed[np.arange(d), X]  # (n, d, k)
    sum_emb = emb.sum(axis=1)     # (n, k)
    sum_emb_sq = (emb * emb).sum(axis=1)
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    return lin + inter


def train_fm(X, y, k, lr, epochs, rng, X_val=None, y_val=None):
    n, d = X.shape
    # initialize
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            # forward
            logits = fm_forward(xb, linear, embed, bias, k)
            p = sigmoid(logits)
            # BCE gradient
            grad = (p - yb).astype(np.float32)  # (batch,)
            # linear gradient
            # for each feature j, we add grad to linear[j, xb[:,j]]
            grad_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_lin[j], xb[:, j], grad)
            grad_lin /= len(yb)
            grad_lin += L2 * linear
            # embedding gradient
            # inter gradient w.r.t embeddings: for each feature j, each sample i, each factor f:
            # d inter / d v_{j, x_{ij}, f} = (sum_emb_f - v_{j, x_{ij}, f}) * grad_i
            # We can compute efficiently:
            emb_gathered = embed[np.arange(d), xb]  # (batch, d, k)
            sum_emb = emb_gathered.sum(axis=1)      # (batch, k)
            # grad shape (batch, 1, 1) for broadcasting
            g = grad[:, None, None]  # (batch, 1, 1)
            # gradient for embeddings: (sum_emb[:, None, :] - emb_gathered) * g
            grad_emb = (sum_emb[:, None, :] - emb_gathered) * g  # (batch, d, k)
            # accumulate over batch
            grad_emb_accum = np.zeros_like(embed)
            for j in range(d):
                np.add.at(grad_emb_accum[j], xb[:, j], grad_emb[:, j, :])
            grad_emb_accum /= len(yb)
            grad_emb_accum += L2 * embed
            # bias gradient
            grad_bias = np.float32(grad.mean())

            # Adam update
            t += 1
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * grad_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (grad_lin * grad_lin)
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb_accum
            v_emb = beta2 * v_emb + (1 - beta2) * (grad_emb_accum * grad_emb_accum)
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            embed -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (grad_bias * grad_bias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # validation check
        if X_val is not None:
            val_logits = fm_forward(X_val, linear, embed, bias, k)
            val_pred = (sigmoid(val_logits) > 0.5).astype(np.int64)
            val_acc = (val_pred == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = (linear.copy(), embed.copy(), bias)

    if best_params is not None:
        linear, embed, bias = best_params
    return linear, embed, bias


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    n = len(X)
    split = int(n * (1 - VAL_FRAC))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Grid search on validation split
    best_acc = -1.0
    best_k, best_lr = K_CHOICES[0], LR_CHOICES[0]
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            linear, embed, bias = train_fm(X_train, y_train, k, lr, EPOCHS_TUNE, rng, X_val, y_val)
            val_logits = fm_forward(X_val, linear, embed, bias, k)
            val_pred = (sigmoid(val_logits) > 0.5).astype(np.int64)
            acc = (val_pred == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_k, best_lr = k, lr

    # Retrain on full data with best hyperparameters
    linear, embed, bias = train_fm(X, y, best_k, best_lr, EPOCHS_FULL, rng)

    # Write weights
    magic = 0x464D4C42  # "FMLB"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label-fm.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x464D4C42, d, k, C; float32 bias;
 *   float32 linear[d][256]; float32 embed[d][256][k].
 */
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
    if (nw < 20 || hd[0] != 0x464D4C42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;
    long expected = 20 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(k, sizeof(float));
    float *sum_emb_sq = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        // linear part
        for (int j = 0; j < d; j++) logit += linear[j * 256 + xi[j]];
        // interaction part
        memset(sum_emb, 0, k * sizeof(float));
        memset(sum_emb_sq, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float v = e[f];
                sum_emb[f] += v;
                sum_emb_sq[f] += v * v;
            }
        }
        for (int f = 0; f < k; f++) {
            logit += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_emb); free(sum_emb_sq);
    return 0;
}
```