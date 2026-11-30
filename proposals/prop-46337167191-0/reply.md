```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which is well-suited for tabular data with mixed categorical/numeric features like Adult. The FM's linear term captures main effects (like logistic regression) while the factorized interaction term adds expressive power with only O(d*k) extra parameters. With a small embedding dimension (k=8) it should beat label-linear's 0.8524 accuracy while keeping inference fast (≈1000 ops/item). If dev accuracy stays ≤0.8524 or inference cost exceeds label-linear by >2×, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    'k': [4, 8],
    'lr': [0.01, 0.003],
    'l2': [1e-4],
    'batch': [64],
    'epochs': 30,
}
SAMPLES_PER_EPOCH = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, W, V, k):
    """X: (m, d) uint8. Returns logits (m,) and sum_V (m, k) for backward."""
    m, d = X.shape
    # Linear part
    lin = np.sum(W[np.arange(d), X.T], axis=0)  # (m,)
    # Interaction part via FM trick
    # sum_V = sum_j V[j, X[:,j], :]  -> (m, k)
    sum_V = np.zeros((m, k), dtype=np.float32)
    sum_V_sq = np.zeros((m, k), dtype=np.float32)
    for j in range(d):
        v = V[j, X[:, j], :]  # (m, k)
        sum_V += v
        sum_V_sq += v * v
    inter = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
    logits = bias + lin + inter
    return logits, sum_V


def fm_backward(X, y, logits, sum_V, bias, W, V, k, l2, batch_size):
    m, d = X.shape
    probs = 1.0 / (1.0 + np.exp(-logits))
    g = (probs - y) / m  # (m,)

    # Gradients
    g_bias = np.sum(g)

    g_W = np.zeros_like(W)
    g_V = np.zeros_like(V)

    # Linear weights gradient
    for j in range(d):
        idx = X[:, j]
        np.add.at(g_W[j], idx, g)

    # Embedding gradients
    for j in range(d):
        idx = X[:, j]
        # For each sample i, grad_V[j, idx[i], f] += g[i] * (sum_V[i, f] - V[j, idx[i], f])
        # We can accumulate per feature value
        for f in range(k):
            # sum_V[:, f] - V[j, idx, f]  -> (m,)
            diff = sum_V[:, f] - V[j, idx, f]
            np.add.at(g_V[j, :, f], idx, g * diff)

    # L2 regularization
    g_W += l2 * W
    g_V += l2 * V

    return g_bias, g_W, g_V


def train_fm(X, y, k, lr, l2, batch_size, epochs, rng):
    n, d = X.shape
    # Initialize parameters
    bias = 0.0
    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    steps_per_epoch = max(1, math.ceil(SAMPLES_PER_EPOCH / n))
    total_steps = epochs * steps_per_epoch

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]

            logits, sum_V = fm_forward(Xb, bias, W, V, k)
            g_bias, g_W, g_V = fm_backward(Xb, yb, logits, sum_V, bias, W, V, k, l2, len(idx))

            t += 1
            # Adam updates
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= lr * m_hat / (np.sqrt(v_hat) + eps)

            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * (g_W * g_W)
            m_hat_W = m_W / (1 - beta1 ** t)
            v_hat_W = v_W / (1 - beta2 ** t)
            W -= lr * m_hat_W / (np.sqrt(v_hat_W) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * (g_V * g_V)
            m_hat_V = m_V / (1 - beta1 ** t)
            v_hat_V = v_V / (1 - beta2 ** t)
            V -= lr * m_hat_V / (np.sqrt(v_hat_V) + eps)

    return bias, W, V


def evaluate(X, y, bias, W, V, k):
    logits, _ = fm_forward(X, bias, W, V, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = len(X_all)
    tune_size = n // 5
    train_X, tune_X = X_all[:-tune_size], X_all[-tune_size:]
    train_y, tune_y = y_all[:-tune_size], y_all[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_state = None

    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                for batch in GRID['batch']:
                    for epochs in [GRID['epochs']]:
                        # Train on first 80%
                        bias, W, V = train_fm(train_X, train_y, k, lr, l2, batch, epochs, rng)
                        acc = evaluate(tune_X, tune_y, bias, W, V, k)
                        if acc > best_acc:
                            best_acc = acc
                            best_params = (k, lr, l2, batch, epochs)
                            best_state = (bias, W, V)

    # Retrain on full data with best hyperparameters
    k, lr, l2, batch, epochs = best_params
    rng_full = np.random.default_rng(SEED)
    bias, W, V = train_fm(X_all, y_all, k, lr, l2, batch, epochs, rng_full)

    # Write weights.bin
    d = card["input"]["bytes"]
    C = card["classes"]
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 32 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: 16 (header) + 4 (bias) + 4*d*256 (W) + 4*d*256*k (V)
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *W = p; p += d * 256;
    const float *V = p; p += d * 256 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(k * sizeof(float));
    float *Vj = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Linear part
        float logit = bias;
        for (int j = 0; j < d; j++) logit += W[j * 256 + xi[j]];

        // Interaction part via FM trick
        memset(sum_V, 0, k * sizeof(float));
        float sum_V_sq[k];
        memset(sum_V_sq, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *v = V + (j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                sum_V[f] += val;
                sum_V_sq[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (sum_V[f] * sum_V[f] - sum_V_sq[f]);

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_V); free(Vj);
    return 0;
}
```