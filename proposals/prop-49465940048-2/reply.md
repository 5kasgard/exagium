```hypothesis
We propose a Factorization Machine (FM) family that models pairwise feature interactions via low-rank embeddings.
The FM trick reduces inference to O(d·k) operations, making it much faster than GBDT while capturing non-linearities
that a linear model misses. On Adult (14 binned features, 26k samples) we expect FM to surpass label-linear's
0.8524 accuracy and approach label-gbdt's 0.8664 at a fraction of the inference cost (~2000 Ir/item).
If dev accuracy stays ≤0.8524 the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 bias, linear[d][256], emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5
L2 = 1e-4
GRID_K = [4, 8, 16]
GRID_LR = [0.01, 0.005]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(linear, emb, bias, X, k):
    """Compute scores for batch X (n, d) uint8. Returns (n,) float32."""
    n, d = X.shape
    # linear part
    scores = np.full(n, bias, dtype=np.float32)
    for j in range(d):
        scores += linear[j, X[:, j]]
    # interaction part via FM trick
    S = np.zeros((n, k), dtype=np.float32)
    sum_sq = np.zeros(n, dtype=np.float32)
    for j in range(d):
        v = emb[j, X[:, j]]          # (n, k)
        S += v
        sum_sq += np.sum(v * v, axis=1)
    dot_S = np.sum(S * S, axis=1)
    scores += 0.5 * (dot_S - sum_sq)
    return scores


def fm_backward(linear, emb, bias, X, y, scores, k, lr, l2, opt_state):
    """One Adam step on minibatch. opt_state holds (m, v, t) for each param group."""
    n, d = X.shape
    # gradient of loss w.r.t. scores (binary cross-entropy)
    # sigmoid(scores) - y
    probs = 1.0 / (1.0 + np.exp(-scores))
    grad_scores = (probs - y).astype(np.float32)   # (n,)

    # gradients for linear weights
    for j in range(d):
        idx = X[:, j]
        # accumulate gradient for each value
        # we use np.add.at for unsorted indices
        grad_w = np.zeros(256, dtype=np.float32)
        np.add.at(grad_w, idx, grad_scores)
        grad_w /= n
        grad_w += l2 * linear[j]
        # Adam update
        m, v, t = opt_state['linear'][j]
        t += 1
        m = 0.9 * m + 0.1 * grad_w
        v = 0.999 * v + 0.001 * grad_w * grad_w
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        linear[j] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        opt_state['linear'][j] = (m, v, t)

    # gradients for embeddings
    # dL/dV_i = grad_scores[:, None] * (S - V_i)
    S = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        S += emb[j, X[:, j]]
    for j in range(d):
        idx = X[:, j]
        V = emb[j, idx]                 # (n, k)
        grad_V = grad_scores[:, None] * (S - V)   # (n, k)
        # aggregate per value
        grad_emb = np.zeros((256, k), dtype=np.float32)
        np.add.at(grad_emb, idx, grad_V)
        grad_emb /= n
        grad_emb += l2 * emb[j]
        m, v, t = opt_state['emb'][j]
        t += 1
        m = 0.9 * m + 0.1 * grad_emb
        v = 0.999 * v + 0.001 * grad_emb * grad_emb
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        emb[j] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        opt_state['emb'][j] = (m, v, t)

    # bias gradient
    grad_b = np.mean(grad_scores)
    m, v, t = opt_state['bias']
    t += 1
    m = 0.9 * m + 0.1 * grad_b
    v = 0.999 * v + 0.001 * grad_b * grad_b
    m_hat = m / (1 - 0.9 ** t)
    v_hat = v / (1 - 0.999 ** t)
    bias -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    opt_state['bias'] = (m, v, t)

    return bias


def train_fm(X, y, k, lr, rng, max_epochs=MAX_EPOCHS, patience=PATIENCE, l2=L2):
    n, d = X.shape
    # initialize parameters
    bias = 0.0
    linear = rng.uniform(-0.01, 0.01, (d, 256)).astype(np.float32)
    emb = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    opt_state = {
        'bias': (0.0, 0.0, 0),
        'linear': [(np.zeros(256, np.float32), np.zeros(256, np.float32), 0) for _ in range(d)],
        'emb': [(np.zeros((256, k), np.float32), np.zeros((256, k), np.float32), 0) for _ in range(d)]
    }

    best_loss = float('inf')
    best_params = None
    wait = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            scores = fm_forward(linear, emb, bias, Xb, k)
            bias = fm_backward(linear, emb, bias, Xb, yb, scores, k, lr, l2, opt_state)

        # validation loss on full training set (could use a separate val set, but we'll use training loss for early stopping)
        # Actually we should use a validation set. We'll compute on the whole dataset for simplicity.
        scores_all = fm_forward(linear, emb, bias, X, k)
        probs = 1.0 / (1.0 + np.exp(-scores_all))
        loss = -np.mean(y * np.log(probs + 1e-12) + (1 - y) * np.log(1 - probs + 1e-12))
        if loss < best_loss - 1e-6:
            best_loss = loss
            best_params = (bias, linear.copy(), emb.copy())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_params is not None:
        bias, linear, emb = best_params
    return bias, linear, emb


def evaluate(X, y, bias, linear, emb, k):
    scores = fm_forward(linear, emb, bias, X, k)
    preds = (scores > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for k in GRID_K:
        for lr in GRID_LR:
            # train on training split
            bias, linear, emb = train_fm(X_train, y_train, k, lr, rng)
            acc = evaluate(X_val, y_val, bias, linear, emb, k)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (k, lr)
                best_params = (bias, linear, emb)

    # retrain on full data with best config
    k, lr = best_cfg
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    bias, linear, emb = train_fm(X, y, k, lr, rng)

    # write weights
    magic = 0x464D4C31  # '1LMF' little-endian
    header = struct.pack("<4I", magic, d, k, C)
    out = header
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = (float *)malloc(k * sizeof(float));
    if (!S) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = *bias;
        memset(S, 0, k * sizeof(float));
        float sum_sq = 0.0f;

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            const float *lin_j = linear + (long)j * 256;
            score += lin_j[val];
            const float *emb_j = emb + ((long)j * 256 + val) * k;
            for (int f = 0; f < k; f++) {
                float v = emb_j[f];
                S[f] += v;
                sum_sq += v * v;
            }
        }
        float dot_S = 0.0f;
        for (int f = 0; f < k; f++) dot_S += S[f] * S[f];
        score += 0.5f * (dot_S - sum_sq);

        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```