```hypothesis
Propose a Factorization Machine (FM) family: all 14 features are treated as categorical (256 bins each).
FM adds pairwise interactions via low-rank embeddings (dimension k), capturing feature crosses that
linear models miss. On tabular data with mixed ordinal/categorical features, FM often outperforms
linear models at modest cost. We tune k, learning rate, and L2 on the last 20% of train.in, then
retrain on all data. If dev accuracy ≤ 0.8524 (label-linear) or instructions/item exceed label-linear,
the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter search space (tuned on last 20% of train.in)
K_CHOICES = [2, 4, 8]
LR_CHOICES = [0.01, 0.03, 0.1]
L2_CHOICES = [0.0, 1e-4, 1e-3]
MAX_EPOCHS = 100
BATCH = 256
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, w0, W, V):
    """X: (n, d) uint8, W: (d, 256), V: (d, 256, k) -> scores (n,)"""
    n, d = X.shape
    k = V.shape[2]
    linear = np.full(n, w0, dtype=np.float32)
    for i in range(d):
        linear += W[i, X[:, i]]
    # pairwise dot products
    pairwise = np.zeros(n, dtype=np.float32)
    # Use the fact that sum_{i<j} <v_i, v_j> = 0.5 * ( (sum_i v_i)^2 - sum_i v_i^2 )
    # For each sample, we can compute sum of embeddings and sum of squares.
    # This reduces O(d^2 k) to O(d k).
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v2 = np.zeros((n, k), dtype=np.float32)
    for i in range(d):
        v_i = V[i, X[:, i]]  # (n, k)
        sum_v += v_i
        sum_v2 += v_i * v_i
    pairwise = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    return linear + pairwise

def train_fm(X, y, w0, W, V, lr, l2, batch, epochs, rng):
    n, d = X.shape
    k = V.shape[2]
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W = np.zeros_like(W); v_W = np.zeros_like(W)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]; yb = y[idx]
            # forward
            n_b = len(idx)
            linear = np.full(n_b, w0, dtype=np.float32)
            sum_v = np.zeros((n_b, k), dtype=np.float32)
            sum_v2 = np.zeros((n_b, k), dtype=np.float32)
            for i in range(d):
                linear += W[i, xb[:, i]]
                v_i = V[i, xb[:, i]]
                sum_v += v_i
                sum_v2 += v_i * v_i
            pairwise = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            scores = linear + pairwise
            probs = sigmoid(scores)
            # gradients
            grad = (probs - yb).astype(np.float32)  # (n_b,)
            # w0
            g_w0 = grad.mean() + l2 * w0
            # W
            g_W = np.zeros_like(W)
            for i in range(d):
                # each category gradient: sum over samples where xb[:,i]==c
                # vectorized via bincount
                for c in range(256):
                    mask = (xb[:, i] == c)
                    if np.any(mask):
                        g_W[i, c] = grad[mask].mean() + l2 * W[i, c]
            # V
            g_V = np.zeros_like(V)
            # For each feature i, gradient for V[i, c] = sum_{j!=i} V[j, x_j] * grad
            # We can compute efficiently: for each sample, the interaction gradient for feature i is grad * (sum_v - v_i)
            # So we accumulate over samples.
            # Since d=14, k small, we can loop over features.
            for i in range(d):
                # sum_v_minus_i = sum_v - V[i, xb[:, i]]
                v_i = V[i, xb[:, i]]
                sum_v_minus_i = sum_v - v_i
                # grad_expanded: (n_b, k)
                grad_expanded = grad[:, None] * sum_v_minus_i
                # accumulate per category
                for c in range(256):
                    mask = (xb[:, i] == c)
                    if np.any(mask):
                        g_V[i, c] = grad_expanded[mask].mean(axis=0) + l2 * V[i, c]
            # Adam updates
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            W -= lr * (m_W / (1 - beta1**t)) / (np.sqrt(v_W / (1 - beta2**t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= lr * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    return w0, W, V

def eval_accuracy(X, y, w0, W, V):
    scores = fm_forward(X, w0, W, V)
    preds = (scores > 0).astype(np.int64)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n_all = len(y_all)
    # split: last 20% for tuning
    split = int(0.8 * n_all)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                # initialize
                w0 = 0.0
                W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
                V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
                # train with early stopping on tune
                wait = 0
                best_local_acc = -1.0
                best_local_model = None
                for epoch in range(MAX_EPOCHS):
                    w0, W, V = train_fm(X_train, y_train, w0, W, V, lr, l2, BATCH, 1, rng)
                    acc = eval_accuracy(X_tune, y_tune, w0, W, V)
                    if acc > best_local_acc:
                        best_local_acc = acc
                        best_local_model = (w0.copy(), W.copy(), V.copy())
                        wait = 0
                    else:
                        wait += 1
                        if wait >= PATIENCE:
                            break
                if best_local_acc > best_acc:
                    best_acc = best_local_acc
                    best_params = (k, lr, l2)
                    best_model = best_local_model

    # retrain on full data with best params
    k, lr, l2 = best_params
    w0, W, V = best_model
    # continue training on full data for a few more epochs (or full MAX_EPOCHS)
    # We'll just train for MAX_EPOCHS on full data starting from best_model
    w0, W, V = train_fm(X_all, y_all, w0, W, V, lr, l2, BATCH, MAX_EPOCHS, rng)

    # write weights.bin
    # format: magic, d, k, C, w0, W[d][256], V[d][256][k]
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4if", magic, d, k, C, w0)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *ptr = (float *)(hd + 4);
    float w0 = *ptr++;
    // W: d * 256
    float *W = ptr; ptr += (long)d * 256;
    // V: d * 256 * k
    float *V = ptr; ptr += (long)d * 256 * k;
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // We'll compute sum of embeddings and sum of squares per sample.
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        // linear part
        float linear = w0;
        for (int j = 0; j < d; j++) linear += W[j * 256 + xi[j]];
        // pairwise via (sum_v)^2 - sum_v2
        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_v2, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int kk = 0; kk < k; kk++) {
                float val = v[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }
        float pairwise = 0.0f;
        for (int kk = 0; kk < k; kk++) pairwise += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        pairwise *= 0.5f;
        float score = linear + pairwise;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(sum_v); free(sum_v2);
    return 0;
}
```