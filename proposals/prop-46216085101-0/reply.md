```hypothesis
Family: label-fm (Factorization Machine of degree 2).
Why: The Adult dataset has strong feature interactions (e.g., education × occupation, marital-status × sex) that a linear model misses. A degree-2 FM captures all pairwise interactions via low-rank embeddings (k=8) while keeping inference fast: 14 features × 256 categories × 8 factors ≈ 29 k parameters. With Adam and L2, it should beat label-linear's 0.8524 at ~2× its instruction cost.
Failure signal: dev accuracy ≤ 0.8524 or Ir/item > 1500 (2× label-linear).
```

```python
"""Factorization Machine (degree 2) for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights: magic 0x464D3231, d, k, C; float32 bias, linear[d*256], embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]
L2_CHOICES = [1e-4, 1e-3]
SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X_idx, linear, embed, bias, d, k):
    """X_idx: (n, d) uint8. Returns logits (n,)."""
    n = X_idx.shape[0]
    lin = bias + np.sum(linear[X_idx], axis=1)  # (n,)
    # Embedding sum per example: (n, k)
    emb_sum = np.zeros((n, k), np.float32)
    emb_sq_sum = np.zeros((n, k), np.float32)
    for j in range(d):
        e = embed[j * 256 * k : (j + 1) * 256 * k].reshape(256, k)
        idx = X_idx[:, j]
        emb_sum += e[idx]
        emb_sq_sum += e[idx] ** 2
    inter = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)
    return lin + inter

def train_fm(X_idx, y, d, k, lr, l2, rng):
    n = X_idx.shape[0]
    # Initialize parameters
    linear = np.zeros(d * 256, np.float32)
    embed = (rng.normal(0, 0.01, d * 256 * k)).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    m_bias, v_bias = 0.0, 0.0
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_idx[idx], y[idx]
            # Forward
            lin_part = bias + np.sum(linear[xb], axis=1)
            emb_sum = np.zeros((len(idx), k), np.float32)
            emb_sq_sum = np.zeros((len(idx), k), np.float32)
            for j in range(d):
                e = embed[j * 256 * k : (j + 1) * 256 * k].reshape(256, k)
                vals = xb[:, j]
                emb_sum += e[vals]
                emb_sq_sum += e[vals] ** 2
            inter = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)
            logits = lin_part + inter
            # Binary logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (batch,)
            # Gradients
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin, j * 256 + vals, grad)
                e = embed[j * 256 * k : (j + 1) * 256 * k].reshape(256, k)
                # Interaction gradient: for each factor f, d/dv = (sum_emb - v) * grad
                for f in range(k):
                    sum_f = emb_sum[:, f]
                    v_f = e[vals, f]
                    g = (sum_f - v_f) * grad
                    np.add.at(g_emb, j * 256 * k + vals * k + f, g)
            # L2 regularization
            g_lin += l2 * linear
            g_emb += l2 * embed
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1 ** t)) / (math.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= lr * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= lr * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)
    return bias, linear, embed

def accuracy(X_idx, y, linear, embed, bias, d, k):
    logits = fm_forward(X_idx, linear, embed, bias, d, k)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_model = -1, None, None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                bias, linear, embed = train_fm(X_tr, y_tr, d, k, lr, l2, np.random.default_rng(SEED))
                acc = accuracy(X_val, y_val, linear, embed, bias, d, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (bias, linear, embed)
    print(f"Best tuning: k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best params
    k, lr, l2 = best_params
    bias, linear, embed = train_fm(X, y, d, k, lr, l2, np.random.default_rng(SEED))
    # Write weights
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3231, int32 d, k, C; float32 bias, linear[d*256], embed[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d < 1 || k < 1) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * k);
    float *emb_sq_sum = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float logit = bias;
        for (int f = 0; f < k; f++) { emb_sum[f] = 0.0f; emb_sq_sum[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *e = embed + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                emb_sum[f] += val;
                emb_sq_sum[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += emb_sum[f] * emb_sum[f] - emb_sq_sum[f];
        logit += 0.5f * inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(emb_sum); free(emb_sq_sum);
    return 0;
}
```