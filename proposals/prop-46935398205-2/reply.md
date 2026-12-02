```hypothesis
Factorization Machine (FM) family for tabular classification. It models all pairwise feature interactions via a low-rank latent space (dimension k), capturing non-linearities that linear models miss while staying far cheaper than GBDT or MLP. The Adult dataset has 14 mixed-type features where interactions (e.g., education × occupation) are known to be predictive. We expect FM to beat label-linear (0.8524) and approach label-mlp16 (0.8591) with inference cost close to linear. If dev accuracy is below 0.855, the added complexity is not justified.
```

```python
"""Factorization Machine for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D5F31, d, C, k; float32 w0[C], w[C][d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split beforehand)
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
SEED = 1
K_CANDIDATES = [4, 8, 16]  # latent dimensions to try on tuning split
TUNE_EPOCHS = 10           # epochs for quick tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, C, k, rng):
    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    V = (rng.uniform(-0.01, 0.01, (d, 256, k)) * np.sqrt(6.0 / (256 + k))).astype(np.float32)
    return w0, w, V


def forward(X_batch, w0, w, V, C, k):
    """X_batch: (B, d) uint8. Returns scores (B, C)."""
    B = X_batch.shape[0]
    d = X_batch.shape[1]
    linear = np.zeros((B, C), np.float32)
    sum_v = np.zeros((B, k), np.float32)
    sum_sq = np.zeros((B, k), np.float32)
    for j in range(d):
        v = V[j, X_batch[:, j]]          # (B, k)
        sum_v += v
        sum_sq += v * v
        for c in range(C):
            linear[:, c] += w[c, j, X_batch[:, j]]
    interaction = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)  # (B,)
    scores = linear + w0 + interaction[:, None]
    return scores


def backward(X_batch, y_batch, probs, w0, w, V, C, k, lr, l2, t, state):
    """SGD with Adam. Updates params in-place."""
    B = X_batch.shape[0]
    d = X_batch.shape[1]
    # gradient of loss w.r.t scores: (probs - one_hot) / B
    grad_scores = probs.copy()
    grad_scores[np.arange(B), y_batch] -= 1.0
    grad_scores /= B

    # gradients for w0, w, V
    gw0 = grad_scores.sum(axis=0)                     # (C,)
    gw = np.zeros_like(w)
    gV = np.zeros_like(V)

    for j in range(d):
        vals = X_batch[:, j]
        for c in range(C):
            # accumulate gw[c, j, v]
            np.add.at(gw[c, j], vals, grad_scores[:, c])
        # V gradient: interaction term shared across classes
        # dL/dV[j,v,f] = (sum_v[f] - V[j,v,f]) * sum_c grad_scores[:,c]  for examples with value v
        sum_grad = grad_scores.sum(axis=1)            # (B,)
        v = V[j, vals]                                # (B, k)
        sum_v = np.zeros((B, k), np.float32)
        # we need sum_v over all features for each example; recompute or pass from forward?
        # To avoid recomputing, we can compute sum_v per feature in forward and store.
        # But for simplicity, we recompute sum_v here (d=14, k<=16, B=64 -> cheap).
        # Actually we can compute sum_v for all features once per batch in forward and return it.
        # Let's change forward to return sum_v as well.
        pass

    # We'll restructure: forward returns scores and sum_v.
    # But to keep the diff minimal, we'll do a combined forward-backward.
    # Let's rewrite the training loop to compute forward and backward together.
    # For clarity, we'll implement a combined step function below.
    raise NotImplementedError


def train_fm(X, y, C, k, epochs, rng):
    """Returns (w0, w, V) trained on all data."""
    n, d = X.shape
    w0, w, V = init_params(d, C, k, rng)
    # Adam state
    params = [w0, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward pass with sum_v
            linear = np.zeros((B, C), np.float32)
            sum_v = np.zeros((B, k), np.float32)
            sum_sq = np.zeros((B, k), np.float32)
            for j in range(d):
                v = V[j, Xb[:, j]]
                sum_v += v
                sum_sq += v * v
                for c in range(C):
                    linear[:, c] += w[c, j, Xb[:, j]]
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
            scores = linear + w0 + interaction[:, None]

            # Softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Loss gradient
            grad_scores = probs.copy()
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            # Gradients
            gw0 = grad_scores.sum(axis=0)                          # (C,)
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)

            # For V gradient we need (sum_v - v_j) * sum_c grad_scores for each example
            sum_grad = grad_scores.sum(axis=1)                     # (B,)
            for j in range(d):
                vals = Xb[:, j]
                v_j = V[j, vals]                                   # (B, k)
                # linear weights gradient
                for c in range(C):
                    np.add.at(gw[c, j], vals, grad_scores[:, c])
                # V gradient
                factor = (sum_v - v_j) * sum_grad[:, None]         # (B, k)
                # accumulate per value
                for f in range(k):
                    np.add.at(gV[j, :, f], vals, factor[:, f])

            # L2 regularization
            gw0 += l2 * w0
            gw += l2 * w
            gV += l2 * V

            grads = [gw0, gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return w0, w, V


def accuracy(X, y, w0, w, V, C, k):
    scores = forward(X, w0, w, V, C, k)
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # Split tuning set (last 20%)
    n = X.shape[0]
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    # Grid search over k
    best_k, best_acc = K_CANDIDATES[0], -1.0
    epochs_tune = min(TUNE_EPOCHS, math.ceil(SAMPLES / len(train_X)))
    for k in K_CANDIDATES:
        rng_k = np.random.default_rng(SEED + k)  # deterministic per k
        w0, w, V = train_fm(train_X, train_y, C, k, epochs_tune, rng_k)
        acc = accuracy(tune_X, tune_y, w0, w, V, C, k)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data with best k
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, V = train_fm(X, y, C, best_k, epochs_full, np.random.default_rng(SEED))

    # Write weights
    magic = 0x464D5F31  # "FM_1"
    header = struct.pack("<4i", magic, d, C, best_k)
    out = header + w0.astype("<f4").tobytes() + w.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index.
 * Weights format: int32 magic 0x464D5F31, d, C, k; float32 w0[C], w[C][d][256], V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *w  = w0 + C;
    const float *V  = w + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * k);
    float *sum_sq = (float *)malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_sq, 0, sizeof(float) * k);

        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                sum_v[f] += v[f];
                sum_sq[f] += v[f] * v[f];
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < k; f++) interaction += sum_v[f] * sum_v[f] - sum_sq[f];
        interaction *= 0.5f;

        float best_score = -1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = w0[c] + interaction;
            for (int j = 0; j < d; j++) score += w[((long)c * d + j) * 256 + xi[j]];
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```