```hypothesis
Family: label-fm (Factorization Machine).  
Why: Adult income classification benefits from feature interactions (e.g., education × occupation). A low-rank FM captures all pairwise interactions with O(d·k) parameters (k=4), adding minimal cost over linear models. It should beat label-linear (0.8524) and approach label-mlp16 (0.8591) while keeping inference near linear speed.  
Failure: If interactions are weak or rank too low, accuracy may not exceed linear. Overfitting on the tuning split could hurt dev accuracy.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exports: magic 0x464D3131, d, k, C=2; float32 w0, w[d][256], v[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (could be tuned on the tuning split)
SEED = 1
K_LIST = [2, 4, 8]
LR_LIST = [0.01, 0.03]
BATCH = 256
EPOCHS_TUNE = 10
EPOCHS_FULL = 20
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def forward(x_batch, w0, w, v, k):
    """x_batch: (B, d) uint8. Returns logits (B,)."""
    B, d = x_batch.shape
    linear = np.full(B, w0, dtype=np.float32)
    for j in range(d):
        linear += w[j, x_batch[:, j]]
    sum_v = np.zeros((B, k), dtype=np.float32)
    sum_v_sq = np.zeros((B, k), dtype=np.float32)
    for j in range(d):
        v_j = v[j, x_batch[:, j]]          # (B, k)
        sum_v += v_j
        sum_v_sq += v_j * v_j
    interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    return linear + interaction

def loss_accuracy(logits, y):
    p = sigmoid(logits)
    eps = 1e-12
    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    pred = (logits > 0).astype(np.int64)
    acc = np.mean(pred == y)
    return loss, acc

def train_step(x_batch, y_batch, w0, w, v, k, lr, l2, state, t):
    """Adam update for one minibatch. Returns updated params and state."""
    B, d = x_batch.shape
    # Forward
    linear = np.full(B, w0, dtype=np.float32)
    for j in range(d):
        linear += w[j, x_batch[:, j]]
    sum_v = np.zeros((B, k), dtype=np.float32)
    sum_v_sq = np.zeros((B, k), dtype=np.float32)
    v_j_vals = []
    for j in range(d):
        v_j = v[j, x_batch[:, j]]
        v_j_vals.append(v_j)
        sum_v += v_j
        sum_v_sq += v_j * v_j
    interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    logits = linear + interaction
    p = sigmoid(logits)
    dlogit = p - y_batch.astype(np.float32)   # (B,)

    # Gradients
    gw0 = np.mean(dlogit) + l2 * w0
    gw = np.zeros_like(w)
    gv = np.zeros_like(v)

    for j in range(d):
        vals = x_batch[:, j]
        # linear weight gradient
        np.add.at(gw[j], vals, dlogit)
        gw[j] /= B
        gw[j] += l2 * w[j]
        # interaction gradient
        v_j = v_j_vals[j]
        grad_v_j = dlogit[:, None] * (sum_v - v_j)   # (B, k)
        np.add.at(gv[j], vals, grad_v_j)
        gv[j] /= B
        gv[j] += l2 * v[j]

    # Adam update
    t += 1
    params = [w0, w, v]
    grads = [gw0, gw, gv]
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v_adam = state[i]
        m *= 0.9; m += 0.1 * g
        v_adam *= 0.999; v_adam += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v_adam / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params, state, t

def evaluate(X, y, w0, w, v, k, batch_size):
    n = X.shape[0]
    total_loss, total_acc, total = 0.0, 0.0, 0
    for s in range(0, n, batch_size):
        idx = slice(s, min(s + batch_size, n))
        logits = forward(X[idx], w0, w, v, k)
        loss, acc = loss_accuracy(logits, y[idx])
        b = idx.stop - idx.start
        total_loss += loss * b
        total_acc += acc * b
        total += b
    return total_loss / total, total_acc / total

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    tune_start = int(0.8 * n)
    train_idx = np.arange(tune_start)
    tune_idx = np.arange(tune_start, n)

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_params = None
    best_k = 4
    best_lr = 0.01

    # Simple grid search on tuning split
    for k in K_LIST:
        for lr in LR_LIST:
            # Initialize
            w0 = np.float32(0.0)
            w = np.zeros((d, 256), dtype=np.float32)
            v = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
            state = [
                (np.zeros_like(w0), np.zeros_like(w0)),
                (np.zeros_like(w), np.zeros_like(w)),
                (np.zeros_like(v), np.zeros_like(v)),
            ]
            t = 0

            # Train on train_idx for a few epochs
            for epoch in range(EPOCHS_TUNE):
                order = rng.permutation(train_idx)
                for s in range(0, len(train_idx), BATCH):
                    idx = order[s:s + BATCH]
                    x_batch = X[idx]
                    y_batch = y[idx]
                    (w0, w, v), state, t = train_step(
                        x_batch, y_batch, w0, w, v, k, lr, L2, state, t
                    )

            # Evaluate on tuning split
            _, acc = evaluate(X[tune_idx], y[tune_idx], w0, w, v, k, BATCH)
            if acc > best_acc:
                best_acc = acc
                best_k = k
                best_lr = lr
                best_params = (w0.copy(), w.copy(), v.copy())

    # Retrain on full data with best hyperparameters
    k = best_k
    lr = best_lr
    w0, w, v = best_params
    state = [
        (np.zeros_like(w0), np.zeros_like(w0)),
        (np.zeros_like(w), np.zeros_like(w)),
        (np.zeros_like(v), np.zeros_like(v)),
    ]
    t = 0
    for epoch in range(EPOCHS_FULL):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            (w0, w, v), state, t = train_step(
                x_batch, y_batch, w0, w, v, k, lr, L2, state, t
            )

    # Write weights.bin
    # Format: magic(4), d(4), k(4), C(4) [C=2], w0(4), w[d][256](4*d*256), v[d][256][k](4*d*256*k)
    magic = 0x464D3131
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array(w0, dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (1L + k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * k);
    float *sum_v_sq = (float *)malloc(sizeof(float) * k);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = w0;
        for (int kk = 0; kk < k; kk++) { sum_v[kk] = 0.0f; sum_v_sq[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += w[(long)j * 256 + val];
            const float *v_j = v + ((long)j * 256 + val) * k;
            for (int kk = 0; kk < k; kk++) {
                float vv = v_j[kk];
                sum_v[kk] += vv;
                sum_v_sq[kk] += vv * vv;
            }
        }

        float interaction = 0.0f;
        for (int kk = 0; kk < k; kk++) {
            interaction += sum_v[kk] * sum_v[kk] - sum_v_sq[kk];
        }
        interaction *= 0.5f;

        float logit = linear + interaction;
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```