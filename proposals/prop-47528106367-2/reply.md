```hypothesis
Family: label-fm (factorization machine). It models all pairwise feature interactions via low-rank embeddings, which suits tabular data with mixed categorical/ordinal features. On Adult, interactions (e.g., education×occupation) are known to boost accuracy over linear models. If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds label-mlp16 (2325 Ir/item), the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exported weights: magic 0x464D4C31, d, k, C; float32 bias, linear[d*256], embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid (tuned on last 20% of train.in)
K_GRID = [2, 4, 8]
LR_GRID = [0.01, 0.03, 0.1]
L2_GRID = [1e-4, 1e-3, 1e-2]
MAX_EPOCHS = 50
BATCH = 64
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(xi, bias, linear, embed, d, k):
    """Compute FM score for a single example (xi: d uint8)."""
    score = bias
    sum_v = np.zeros(k, dtype=np.float32)
    sum_v_sq = np.zeros(k, dtype=np.float32)
    for i in range(d):
        val = xi[i]
        idx = i * 256 + val
        score += linear[idx]
        v = embed[idx * k : (idx + 1) * k]
        sum_v += v
        sum_v_sq += v * v
    score += 0.5 * np.sum(sum_v * sum_v - sum_v_sq)
    return score

def fm_grad(xi, d_score, linear, embed, d, k, l2, grad_linear, grad_embed):
    """Accumulate gradients for a single example."""
    sum_v = np.zeros(k, dtype=np.float32)
    for i in range(d):
        val = xi[i]
        idx = i * 256 + val
        grad_linear[idx] += d_score + l2 * linear[idx]
        v = embed[idx * k : (idx + 1) * k]
        sum_v += v
    for i in range(d):
        val = xi[i]
        idx = i * 256 + val
        v = embed[idx * k : (idx + 1) * k]
        grad_embed[idx * k : (idx + 1) * k] += d_score * (sum_v - v) + l2 * v

def train_fm(X, y, d, k, lr, l2, epochs, rng):
    n = X.shape[0]
    n_params_linear = d * 256
    n_params_embed = d * 256 * k
    bias = np.float32(0.0)
    linear = np.zeros(n_params_linear, dtype=np.float32)
    embed = rng.normal(0, 0.01, n_params_embed).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            g_bias = 0.0
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)
            for xi, yy in zip(xb, yb):
                score = fm_forward(xi, bias, linear, embed, d, k)
                p = sigmoid(score)
                d_score = p - yy
                g_bias += d_score
                fm_grad(xi, d_score, linear, embed, d, k, l2, g_lin, g_emb)
            g_bias /= len(yb)
            g_lin /= len(yb)
            g_emb /= len(yb)

            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            embed -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return bias, linear, embed

def evaluate(X, y, bias, linear, embed, d, k):
    n = X.shape[0]
    correct = 0
    for xi, yy in zip(X, y):
        score = fm_forward(xi, bias, linear, embed, d, k)
        pred = 1 if sigmoid(score) > 0.5 else 0
        if pred == yy:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    tune_size = int(0.2 * n)
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    best_acc = -1.0
    best_cfg = None
    best_bias = best_lin = best_emb = None

    rng_base = np.random.default_rng(SEED)
    for k in K_GRID:
        for lr in LR_GRID:
            for l2 in L2_GRID:
                # deterministic init per config
                rng = np.random.default_rng(SEED)
                bias, linear, embed = train_fm(train_X, train_y, d, k, lr, l2, MAX_EPOCHS, rng)
                acc = evaluate(tune_X, tune_y, bias, linear, embed, d, k)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (k, lr, l2)
                    best_bias, best_lin, best_emb = bias, linear, embed

    # Retrain on full data with best config
    k, lr, l2 = best_cfg
    rng = np.random.default_rng(SEED)
    bias, linear, embed = train_fm(X, y, d, k, lr, l2, MAX_EPOCHS, rng)

    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, k, C)
    # float32 arrays: bias (1), linear (d*256), embed (d*256*k)
    arr = np.concatenate([
        np.array([bias], dtype=np.float32),
        linear.astype(np.float32),
        embed.astype(np.float32)
    ])
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(arr.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (0..255 each). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 32 || d != 14) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *data = (const float *)(hd + 4);
    const float bias = data[0];
    const float *linear = data + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float score = bias;
        for (int f = 0; f < k; f++) { sum_v[f] = 0.0f; sum_v_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            long idx = (long)j * 256 + val;
            score += linear[idx];
            const float *v = embed + idx * k;
            for (int f = 0; f < k; f++) {
                float vf = v[f];
                sum_v[f] += vf;
                sum_v_sq[f] += vf * vf;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (sum_v[f] * sum_v[f] - sum_v_sq[f]);
        }

        float p = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```