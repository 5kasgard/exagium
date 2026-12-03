```hypothesis
Family: label-fm (Factorization Machine with per-field embeddings).
Why: Adult has 14 fields (6 ordinal quantized to 255 bins, 8 categorical). A linear model ignores field interactions; a full FM captures all pairwise interactions via low-rank embeddings (k=8) with only ~32k parameters. Inference is O(d*k) ≈ 112 FLOPs/item, far cheaper than GBDT/MLP and only ~2× label-linear.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: each of the 14 input bytes is a field with 256 possible values (255=unseen).
Model: logit = w0 + Σ_j w_{j,x_j} + ½ Σ_f ( (Σ_j v_{j,x_j,f})² - Σ_j v_{j,x_j,f}² )
Weights file: magic=0x464D0001, d, k, C=1; float32 bias, linear[d*256], embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.03, 0.1, 0.01]
L2_CHOICES = [1e-4, 1e-3]
EPOCHS = 10
BATCH = 256
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X_idx, bias, linear, embed, k):
    """X_idx: (n, d) uint8. Returns logits (n,)."""
    n, d = X_idx.shape
    lin = bias + np.sum(linear[X_idx], axis=1)  # (n,)
    # interaction: 0.5 * sum_f (sum_j v_jf)^2 - sum_j v_jf^2
    # embed shape (d*256, k). For each sample, gather embeddings for each field.
    v = embed[X_idx]  # (n, d, k)
    sum_v = v.sum(axis=1)               # (n, k)
    sum_v2 = (v * v).sum(axis=1)        # (n, k)
    inter = 0.5 * ((sum_v * sum_v).sum(axis=1) - sum_v2.sum(axis=1))
    return lin + inter

def loss_grad(logits, y):
    """Logistic loss gradient w.r.t logits."""
    p = sigmoid(logits)
    return p - y  # (n,)

def train_fm(X_idx, y, k, lr, l2, epochs, batch, rng):
    n, d = X_idx.shape
    # parameters
    bias = 0.0
    linear = np.zeros(d * 256, np.float32)
    embed = rng.normal(0, 0.01, size=(d * 256, k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X_idx[idx]
            yb = y[idx]
            # forward
            n_b = len(xb)
            lin = bias + np.sum(linear[xb], axis=1)
            v = embed[xb]                 # (n_b, d, k)
            sum_v = v.sum(axis=1)
            sum_v2 = (v * v).sum(axis=1)
            inter = 0.5 * ((sum_v * sum_v).sum(axis=1) - sum_v2.sum(axis=1))
            logits = lin + inter
            # gradient
            g = loss_grad(logits, yb)     # (n_b,)
            # bias grad
            g_bias = g.mean()
            # linear grad: for each field j, each value v, sum g over samples where x_j=v
            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin, j*256 + vals, g)
            g_lin /= n_b
            g_lin += l2 * linear
            # embed grad: ∂inter/∂v_{j,f} = g * (sum_v_f - v_{j,f})
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                v_j = v[:, j, :]          # (n_b, k)
                # sum_v_f per sample
                for f in range(k):
                    sv = sum_v[:, f]      # (n_b,)
                    grad_f = g * (sv - v_j[:, f])  # (n_b,)
                    np.add.at(g_emb[:, f], j*256 + vals, grad_f)
            g_emb /= n_b
            g_emb += l2 * embed
            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= lr * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + eps)
    return bias, linear, embed

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    d = card["input"]["bytes"]
    n = X.shape[0]
    # split last 20% for validation
    val_size = int(n * VAL_FRAC)
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                bias, linear, embed = train_fm(X_train, y_train, k, lr, l2, EPOCHS, BATCH, rng)
                logits = fm_forward(X_val, bias, linear, embed, k)
                pred = (logits > 0).astype(np.int64)
                acc = (pred == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (bias, linear, embed)
    print(f"Best val acc {best_acc:.4f} with k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}", file=sys.stderr)
    # retrain on full data with best hyperparameters
    k, lr, l2 = best_params
    rng = np.random.default_rng(SEED)
    bias, linear, embed = train_fm(X, y, k, lr, l2, EPOCHS, BATCH, rng)
    # write weights
    magic = 0x464D0001
    C = 1  # binary
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format: magic(0x464D0001), d, k, C=1; float32 bias, linear[d*256], embed[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 1 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        for (int f = 0; f < k; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = (long)j * 256 + v;
            logit += linear[base];
            const float *e = embed + (long)base * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                sum_v[f] += val;
                sum_v2[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            float sv = sum_v[f];
            inter += sv * sv - sum_v2[f];
        }
        logit += 0.5f * inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```