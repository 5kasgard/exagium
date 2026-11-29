```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings). Adult has strong pairwise interactions (e.g., education×occupation) that linear models miss; FM captures them with low-rank embeddings, adding only O(d·256·k) params. We tune k on the last 20% of train. Failure: if dev accuracy ≤ label-linear (0.8524) or cost per item exceeds label-linear significantly.
```

```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only. Treats all 14 bytes as 256-category features.
Model: logits_c = b_c + Σ_j W_lin[j, x_j, c] + FM_c(x), where FM_c = 0.5*(||Σ_j V_c[j, x_j]||² - Σ_j ||V_c[j, x_j]||²).
Hyperparameters (k, lr, epochs) chosen on last 20% of train, then retrained on all train."""
import json, math, struct, sys, os

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

SEED = 1
LR_GRID = [0.01, 0.005]
K_GRID = [4, 8, 16]
L2 = 1e-4
BATCH = 256
MAX_EPOCHS_TUNE = 10
MAX_EPOCHS_FULL = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, C, k, rng):
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    V = rng.normal(0, 0.01, (C, d, 256, k)).astype(np.float32)
    return W_lin, b, V

def compute_logits(X, W_lin, b, V, C, k):
    n = X.shape[0]
    logits = b[None, :] + np.sum(W_lin[np.arange(d)[:,None], X.T, :], axis=0).T  # (n, C)
    for c in range(C):
        sum_vec = np.zeros((n, k), np.float32)
        sum_sq = np.zeros(n, np.float32)
        for j in range(d):
            v = V[c, j, X[:, j], :]
            sum_vec += v
            sum_sq += np.sum(v * v, axis=1)
        fm = 0.5 * (np.sum(sum_vec * sum_vec, axis=1) - sum_sq)
        logits[:, c] += fm
    return logits

def accuracy(X, y, W_lin, b, V, C, k):
    logits = compute_logits(X, W_lin, b, V, C, k)
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)

def train_epoch(X, y, W_lin, b, V, C, k, lr, l2, batch, rng, state, step):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, batch):
        idx = order[s:s+batch]
        xb, yb = X[idx], y[idx]
        bsz = xb.shape[0]

        # forward
        logits = b[None, :] + np.sum(W_lin[np.arange(d)[:,None], xb.T, :], axis=0).T
        sum_vecs = np.zeros((C, bsz, k), np.float32)
        sum_sqs = np.zeros((C, bsz), np.float32)
        for c in range(C):
            for j in range(d):
                v = V[c, j, xb[:, j], :]
                sum_vecs[c] += v
                sum_sqs[c] += np.sum(v * v, axis=1)
            fm = 0.5 * (np.sum(sum_vecs[c] * sum_vecs[c], axis=1) - sum_sqs[c])
            logits[:, c] += fm

        # softmax + cross-entropy gradient
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(bsz), yb] -= 1.0
        dL_dlogits = probs / bsz  # (bsz, C)

        # gradients
        grad_b = np.sum(dL_dlogits, axis=0)
        grad_W_lin = np.zeros_like(W_lin)
        grad_V = np.zeros_like(V)

        for j in range(d):
            xj = xb[:, j]
            for c in range(C):
                np.add.at(grad_W_lin[j, :, c], xj, dL_dlogits[:, c])

        for c in range(C):
            for j in range(d):
                xj = xb[:, j]
                v = V[c, j, xj, :]
                g = (sum_vecs[c] - v) * dL_dlogits[:, c][:, None]
                np.add.at(grad_V[c, j, :, :], xj, g)

        # L2 regularization
        grad_W_lin += l2 * W_lin
        grad_V += l2 * V
        grad_b += l2 * b

        # Adam update
        step[0] += 1
        t = step[0]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        params = [W_lin, b, V]
        grads = [grad_W_lin, grad_b, grad_V]
        for i, (p, g) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= beta1; m += (1 - beta1) * g
            v *= beta2; v += (1 - beta2) * g * g
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_model(X_tr, y_tr, X_val, y_val, d, C, k, lr, epochs, l2, batch, rng):
    W_lin, b, V = init_params(d, C, k, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [W_lin, b, V]]
    step = [0]
    best_acc = -1.0
    best_params = None
    for ep in range(epochs):
        train_epoch(X_tr, y_tr, W_lin, b, V, C, k, lr, l2, batch, rng, state, step)
        acc = accuracy(X_val, y_val, W_lin, b, V, C, k)
        if acc > best_acc:
            best_acc = acc
            best_params = (W_lin.copy(), b.copy(), V.copy())
    return best_params, best_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    idx = np.arange(n)
    tr_idx, val_idx = idx[:-tune_size], idx[-tune_size:]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_k, best_lr, best_acc = None, None, -1.0
    for k in K_GRID:
        for lr in LR_GRID:
            params, acc = train_model(X_tr, y_tr, X_val, y_val, d, C, k, lr, MAX_EPOCHS_TUNE, L2, BATCH, rng)
            if acc > best_acc:
                best_acc, best_k, best_lr = acc, k, lr
                best_params_tune = params

    # retrain on full data with best hyperparameters
    rng_full = np.random.default_rng(SEED)
    W_lin, b, V = init_params(d, C, best_k, rng_full)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [W_lin, b, V]]
    step = [0]
    for _ in range(MAX_EPOCHS_FULL):
        train_epoch(X, y, W_lin, b, V, C, best_k, best_lr, L2, BATCH, rng_full, state, step)

    # write weights.bin
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, best_k, C)
    linear_bytes = W_lin.astype("<f4").tobytes()
    bias_bytes = b.astype("<f4").tobytes()
    embed_bytes = V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + linear_bytes + bias_bytes + embed_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (argmax). */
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
    if (C < 1 || C > 256 || k < 1 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C + (long)C * d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *b = W_lin + (long)d * 256 * C;
    const float *V = b + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_vec = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // linear part
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = W_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        // FM part per class
        for (int c = 0; c < C; c++) {
            memset(sum_vec, 0, k * sizeof(float));
            float sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                const float *v = V + ((long)c * d * 256 * k + (long)j * 256 * k + xi[j] * k);
                for (int kk = 0; kk < k; kk++) {
                    float val = v[kk];
                    sum_vec[kk] += val;
                    sum_sq += val * val;
                }
            }
            float sum_vec_sq = 0.0f;
            for (int kk = 0; kk < k; kk++) sum_vec_sq += sum_vec[kk] * sum_vec[kk];
            logits[c] += 0.5f * (sum_vec_sq - sum_sq);
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```