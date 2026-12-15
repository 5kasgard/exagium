```hypothesis
Factorization Machine (FM) with low-rank embeddings captures pairwise feature interactions efficiently.
On tabular data with mixed ordinal/categorical features, FMs often outperform linear models while maintaining fast inference via precomputed embeddings.
If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear significantly, the approach fails.
```

```python
"""Factorization Machine for tabular classification (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, d, k, C; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"k": 4, "lr": 0.03, "l2": 1e-4, "epochs": 10},
    {"k": 8, "lr": 0.03, "l2": 1e-4, "epochs": 10},
    {"k": 16, "lr": 0.01, "l2": 1e-4, "epochs": 10},
    {"k": 8, "lr": 0.1, "l2": 1e-3, "epochs": 10},
    {"k": 8, "lr": 0.03, "l2": 1e-3, "epochs": 10},
]
FINAL_EPOCHS = 30
BATCH = 256
SEED = 1
MAGIC = 0x464D3130  # "FM10"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_fm(X, y, d, k, lr, l2, epochs, rng, X_val=None, y_val=None):
    n = X.shape[0]
    # Flattened parameters: linear (d*256), emb (d*256, k)
    linear = np.zeros(d * 256, np.float32)
    emb = (rng.normal(0, 0.01, (d * 256, k))).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute feature offsets for gathering
    feat_offset = np.arange(d, dtype=np.int64) * 256

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Indices into flattened tables: (B, d)
            indices = feat_offset + xb.astype(np.int64)

            # Linear part
            lin_scores = linear[indices].sum(axis=1)  # (B,)

            # Embedding part
            emb_batch = emb[indices]                  # (B, d, k)
            sum_v = emb_batch.sum(axis=1)             # (B, k)
            sum_sq = (emb_batch ** 2).sum(axis=1)     # (B, k)
            interaction = 0.5 * ((sum_v ** 2 - sum_sq).sum(axis=1))  # (B,)

            # Score and gradient
            score = bias + lin_scores + interaction
            p = sigmoid(score)
            g = p - yb                                # (B,)

            # Gradients
            dbias = g.mean()
            # Linear gradients: accumulate g per (feature, value)
            dlinear = np.zeros_like(linear)
            np.add.at(dlinear, indices.ravel(), np.repeat(g, d))

            # Embedding gradients: g_i * (sum_v_i - emb_ij)
            # g shape (B,) -> (B,1,1); sum_v (B,k) -> (B,1,k); emb_batch (B,d,k)
            g_emb = g[:, None, None] * (sum_v[:, None, :] - emb_batch)  # (B, d, k)
            demb = np.zeros_like(emb)
            np.add.at(demb, indices.ravel(), g_emb.reshape(-1, k))

            # L2 regularization
            dlinear += l2 * linear
            demb += l2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * (dbias * dbias)
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)
            bias -= lr * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * dlinear
            v_lin = beta2 * v_lin + (1 - beta2) * (dlinear * dlinear)
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_lin_hat / (np.sqrt(v_lin_hat) + eps)

            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * demb
            v_emb = beta2 * v_emb + (1 - beta2) * (demb * demb)
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            emb -= lr * m_emb_hat / (np.sqrt(v_emb_hat) + eps)

        # Validation accuracy (if provided)
        if X_val is not None:
            val_score = predict_fm(X_val, bias, linear, emb, d, k)
            val_pred = (val_score > 0).astype(np.int64)
            acc = (val_pred == y_val).mean()
            # print(f"  epoch {epoch+1}: val_acc={acc:.4f}", file=sys.stderr)

    return bias, linear, emb


def predict_fm(X, bias, linear, emb, d, k):
    n = X.shape[0]
    feat_offset = np.arange(d, dtype=np.int64) * 256
    indices = feat_offset + X.astype(np.int64)  # (n, d)
    lin_scores = linear[indices].sum(axis=1)
    emb_batch = emb[indices]
    sum_v = emb_batch.sum(axis=1)
    sum_sq = (emb_batch ** 2).sum(axis=1)
    interaction = 0.5 * ((sum_v ** 2 - sum_sq).sum(axis=1))
    return bias + lin_scores + interaction


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for cfg in GRID:
        rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        bias, linear, emb = train_fm(X_train, y_train, d, cfg["k"], cfg["lr"], cfg["l2"], cfg["epochs"], rng,
                                     X_val, y_val)
        val_score = predict_fm(X_val, bias, linear, emb, d, cfg["k"])
        val_pred = (val_score > 0).astype(np.int64)
        acc = (val_pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (bias, linear, emb)

    # Retrain on full data with best config
    rng = np.random.default_rng(SEED)
    bias, linear, emb = train_fm(X, y, d, best_cfg["k"], best_cfg["lr"], best_cfg["l2"], FINAL_EPOCHS, rng)

    # Write weights
    k = best_cfg["k"]
    out = struct.pack("<4i", MAGIC, d, k, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular classification.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class 0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int k = (int)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * k * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *pf = (const float *)(wb + 16);
    float bias = pf[0];
    const float *linear = pf + 1;
    const float *emb = linear + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(k * sizeof(float));
    float *sum_sq = (float *)malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = bias;
        for (int f = 0; f < k; f++) { sum_v[f] = 0.0f; sum_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            size_t idx = (size_t)j * 256 + v;
            score += linear[idx];
            const float *e = emb + (size_t)idx * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                sum_v[f] += val;
                sum_sq[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += sum_v[f] * sum_v[f] - sum_sq[f];
        score += 0.5f * inter;

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(sum_v); free(sum_sq);
    return 0;
}
```