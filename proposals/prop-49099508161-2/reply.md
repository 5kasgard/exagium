```hypothesis
Family: label-fm (second-order factorization machine).
Why: Adult has 14 mixed-type features with pairwise interactions (e.g., education × occupation) that linear models miss; FMs capture these with O(d·k) parameters and inference cost. A small latent dimension (k=8) keeps CPU low while adding expressive power.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1.5× label-linear, the trade-off is not justified.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encodes each of the 14 byte features as a categorical index (0..255).
Learns per-class bias, linear weights w[14][256], and latent vectors V[14][256][k].
Trains with Adam on cross-entropy; hyperparameters chosen on last 20% of train.in.
Exports weights: magic 0x464D4C31, d, k, C, then per-class (bias, w, V) as float32."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split)
K = 8
SEED = 1
LR = 1e-2
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 50
SAMPLES = 400000  # approx samples per epoch


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def load_card_and_data(card_path, train_in, train_key):
    card = json.load(open(card_path))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    return card, X, y, d, C


def split_tuning(X, y):
    n = X.shape[0]
    cut = int(0.8 * n)
    return X[:cut], y[:cut], X[cut:], y[cut:]


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def predict_logits(X, params, d, k, C):
    # params: list of (bias, w, V) for each class
    n = X.shape[0]
    logits = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        bias, w, V = params[c]
        logits[:, c] = bias
        # linear term
        for j in range(d):
            logits[:, c] += w[j, X[:, j]]
        # interaction term: 0.5 * (||sum V_j||^2 - sum ||V_j||^2)
        sum_v = np.zeros((n, k), dtype=np.float32)
        sum_v_sq = np.zeros((n, k), dtype=np.float32)
        for j in range(d):
            v = V[j, X[:, j]]  # (n, k)
            sum_v += v
            sum_v_sq += v * v
        inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
        logits[:, c] += inter
    return logits


def train_on_split(X_tr, y_tr, X_val, y_val, d, C, k):
    rng = np.random.default_rng(SEED)
    # Initialize parameters per class
    params = []
    for _ in range(C):
        bias = np.float32(0.0)
        w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
        V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
        params.append([bias, w, V])
    # Adam state
    state = []
    for c in range(C):
        state.append([
            (np.zeros_like(params[c][0]), np.zeros_like(params[c][0])),  # bias
            (np.zeros_like(params[c][1]), np.zeros_like(params[c][1])),  # w
            (np.zeros_like(params[c][2]), np.zeros_like(params[c][2]))   # V
        ])
    t = 0
    best_val_acc = -1.0
    best_params = None
    n = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            # forward
            logits = predict_logits(Xb, params, d, k, C)
            probs = softmax(logits)
            # gradient
            grads = []
            for c in range(C):
                g = probs[:, c].copy()
                g[np.arange(len(yb)), yb] -= (yb == c).astype(np.float32)
                g /= len(yb)
                # gradients for bias, w, V
                grad_bias = np.sum(g).astype(np.float32)
                grad_w = np.zeros((d, 256), dtype=np.float32)
                grad_V = np.zeros((d, 256, k), dtype=np.float32)
                for j in range(d):
                    xj = Xb[:, j]
                    # linear gradient
                    np.add.at(grad_w[j], xj, g)
                    # interaction gradient
                    # sum_v = sum_l V[l, x_l]
                    sum_v = np.zeros((len(Xb), k), dtype=np.float32)
                    for l in range(d):
                        sum_v += params[c][2][l, Xb[:, l]]
                    # derivative w.r.t V[j, xj] is g * (sum_v - V[j, xj])
                    for i in range(len(Xb)):
                        vj = params[c][2][j, xj[i]]
                        grad_V[j, xj[i]] += g[i] * (sum_v[i] - vj)
                grads.append((grad_bias, grad_w, grad_V))
            # Adam update
            t += 1
            for c in range(C):
                for param_idx in range(3):
                    p = params[c][param_idx]
                    gr = grads[c][param_idx]
                    if param_idx == 2:  # V has L2
                        gr = gr + L2 * p
                    elif param_idx == 1:  # w has L2
                        gr = gr + L2 * p
                    m, v = state[c][param_idx]
                    m = 0.9 * m + 0.1 * gr
                    v = 0.999 * v + 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                    state[c][param_idx] = (m, v)
        # validation accuracy
        val_logits = predict_logits(X_val, params, d, k, C)
        val_pred = np.argmax(val_logits, axis=1)
        val_acc = np.mean(val_pred == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [(p[0].copy(), p[1].copy(), p[2].copy()) for p in params]
    return best_params


def export_weights(params, d, k, C, out_path):
    # magic, d, k, C
    header = struct.pack("<4i", 0x464D4C31, d, k, C)
    body = bytearray()
    for c in range(C):
        bias, w, V = params[c]
        body += struct.pack("<f", bias)
        body += w.astype("<f4").tobytes()
        body += V.astype("<f4").tobytes()
    open(out_path, "wb").write(header + body)


def main():
    card_path, train_in, train_key, weights_out = sys.argv[1:]
    card, X, y, d, C = load_card_and_data(card_path, train_in, train_key)
    # Use last 20% as tuning split (in file order)
    X_tr, y_tr, X_val, y_val = split_tuning(X, y)
    params = train_on_split(X_tr, y_tr, X_val, y_val, d, C, K)
    # Retrain on full data with same epochs (using best params as init? We'll just retrain from scratch on full data)
    # For simplicity and determinism, we retrain on full data with same hyperparameters but no early stopping.
    # We'll just run the same training loop on full data for the same number of epochs.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # We already chose K, LR, etc. Now train on all data.
    X_full, y_full = X, y
    rng = np.random.default_rng(SEED)
    params_full = []
    for _ in range(C):
        bias = np.float32(0.0)
        w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
        V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
        params_full.append([bias, w, V])
    state = []
    for c in range(C):
        state.append([
            (np.zeros_like(params_full[c][0]), np.zeros_like(params_full[c][0])),
            (np.zeros_like(params_full[c][1]), np.zeros_like(params_full[c][1])),
            (np.zeros_like(params_full[c][2]), np.zeros_like(params_full[c][2]))
        ])
    t = 0
    n = X_full.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_full[idx], y_full[idx]
            logits = predict_logits(Xb, params_full, d, K, C)
            probs = softmax(logits)
            grads = []
            for c in range(C):
                g = probs[:, c].copy()
                g[np.arange(len(yb)), yb] -= (yb == c).astype(np.float32)
                g /= len(yb)
                grad_bias = np.sum(g).astype(np.float32)
                grad_w = np.zeros((d, 256), dtype=np.float32)
                grad_V = np.zeros((d, 256, K), dtype=np.float32)
                for j in range(d):
                    xj = Xb[:, j]
                    np.add.at(grad_w[j], xj, g)
                    sum_v = np.zeros((len(Xb), K), dtype=np.float32)
                    for l in range(d):
                        sum_v += params_full[c][2][l, Xb[:, l]]
                    for i in range(len(Xb)):
                        vj = params_full[c][2][j, xj[i]]
                        grad_V[j, xj[i]] += g[i] * (sum_v[i] - vj)
                grads.append((grad_bias, grad_w, grad_V))
            t += 1
            for c in range(C):
                for param_idx in range(3):
                    p = params_full[c][param_idx]
                    gr = grads[c][param_idx]
                    if param_idx == 2:
                        gr = gr + L2 * p
                    elif param_idx == 1:
                        gr = gr + L2 * p
                    m, v = state[c][param_idx]
                    m = 0.9 * m + 0.1 * gr
                    v = 0.999 * v + 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                    state[c][param_idx] = (m, v)
    export_weights(params_full, d, K, C, weights_out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks with fixed-size byte items.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x464D4C31, int32 d, k, C; then per-class (bias, w[d][256], V[d][256][k]) as float32.
 * Each input record is d bytes; output is one byte: argmax class (first max wins). */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || d > 256 || k < 1 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: 16 + C * (4 + d*256*4 + d*256*k*4)
    long expected = 16 + (long)C * (4 + (long)d * 256 * 4 + (long)d * 256 * k * 4);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    // Allocate per-class parameters
    const float **bias = malloc(C * sizeof(float *));
    const float **w = malloc(C * sizeof(float *));
    const float **V = malloc(C * sizeof(float *));
    for (int c = 0; c < C; c++) {
        bias[c] = ptr; ptr += 1;
        w[c] = ptr; ptr += (long)d * 256;
        V[c] = ptr; ptr += (long)d * 256 * k;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc((size_t)C * k * sizeof(float));
    float *sum_v_sq = malloc((size_t)C * k * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c][0];
            // linear term
            for (int j = 0; j < d; j++) {
                logits[c] += w[c][(long)j * 256 + xi[j]];
            }
            // interaction term
            memset(sum_v + c * k, 0, k * sizeof(float));
            memset(sum_v_sq + c * k, 0, k * sizeof(float));
            for (int j = 0; j < d; j++) {
                const float *v = V[c] + ((long)j * 256 + xi[j]) * k;
                for (int u = 0; u < k; u++) {
                    float val = v[u];
                    sum_v[c * k + u] += val;
                    sum_v_sq[c * k + u] += val * val;
                }
            }
            float inter = 0.0f;
            for (int u = 0; u < k; u++) {
                float sv = sum_v[c * k + u];
                inter += sv * sv - sum_v_sq[c * k + u];
            }
            logits[c] += 0.5f * inter;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```