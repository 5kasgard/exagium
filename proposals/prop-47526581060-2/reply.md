```hypothesis
Family: label-fm (factorization machine). It learns per-feature-value biases and latent vectors to capture pairwise interactions, which are crucial for tabular data like Adult. With a small latent dimension (k=8), it should beat linear (0.8524) and approach GBDT (0.8664) at lower inference cost than MLP16. If dev accuracy stays below 0.855, the FM is insufficiently expressive for this task.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 256
MAX_EPOCHS_TUNE = 5
MAX_EPOCHS_FULL = 20
SAMPLES_PER_EPOCH = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, w0, bias, V, k):
    n, d = X.shape
    # X is (n, d) uint8
    # bias: (d, 256)
    # V: (d, 256, k)
    # We'll compute per sample
    scores = np.full(n, w0, dtype=np.float32)
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v_sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        idx = X[:, j]  # (n,)
        scores += bias[j, idx]
        v_j = V[j, idx]  # (n, k)
        sum_v += v_j
        sum_v_sq += v_j * v_j
    scores += 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    return scores

def fm_backward(X, y, scores, w0, bias, V, k, l2):
    n, d = X.shape
    # y in {-1, 1}
    # loss = log(1 + exp(-y * scores))
    # grad_scores = -y * sigmoid(-y * scores)
    grad_scores = -y * sigmoid(-y * scores)  # (n,)
    # gradient for w0
    gw0 = np.mean(grad_scores)
    # gradient for bias and V
    gbias = np.zeros_like(bias, dtype=np.float32)
    gV = np.zeros_like(V, dtype=np.float32)
    # For each feature j
    for j in range(d):
        idx = X[:, j]  # (n,)
        # bias gradient
        np.add.at(gbias[j], idx, grad_scores)
        gbias[j] /= n
        # V gradient: need to compute for each latent dimension
        # For each sample i, v = V[j, idx[i]]
        # sum_v = sum over features of V[feature, idx[i]]
        # We'll compute sum_v for all samples first (reuse forward)
        # But we can recompute sum_v here; it's small.
        # Actually we can compute sum_v once outside the loop.
    # We need sum_v per sample. Let's compute it.
    sum_v = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        idx = X[:, j]
        sum_v += V[j, idx]
    # Now for each feature j, gradient for V[j, idx] is:
    # grad_V = grad_scores[:, None] * (sum_v - V[j, idx])   (n, k)
    for j in range(d):
        idx = X[:, j]
        v_j = V[j, idx]
        grad_v = grad_scores[:, None] * (sum_v - v_j) / n
        np.add.at(gV[j], idx, grad_v)
    # L2 regularization
    gw0 += l2 * w0
    gbias += l2 * bias
    gV += l2 * V
    return gw0, gbias, gV

def train_fm(X, y, k, lr, l2, epochs, rng):
    n, d = X.shape
    # Initialize parameters
    w0 = np.float32(0.0)
    bias = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    # Adam moments
    m_w0, v_w0 = 0.0, 0.0
    m_bias = np.zeros_like(bias)
    v_bias = np.zeros_like(bias)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    y_pm = np.where(y == 0, -1.0, 1.0).astype(np.float32)
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X[idx]
            yb = y_pm[idx]
            # Forward
            scores = fm_forward(Xb, w0, bias, V, k)
            # Backward
            gw0, gbias, gV = fm_backward(Xb, yb, scores, w0, bias, V, k, l2)
            t += 1
            # Adam update
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            m_bias = beta1 * m_bias + (1 - beta1) * gbias
            v_bias = beta2 * v_bias + (1 - beta2) * gbias * gbias
            bias -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= lr * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    return w0, bias, V

def evaluate(X, y, w0, bias, V, k):
    scores = fm_forward(X, w0, bias, V, k)
    preds = (scores > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    # Hyperparameter grid
    best_acc = -1
    best_params = None
    for k in [4, 8, 16]:
        for lr in [0.01, 0.003, 0.001]:
            for l2 in [1e-4, 1e-5]:
                # Train on tuning train set
                w0, bias, V = train_fm(X_train, y_train, k, lr, l2, MAX_EPOCHS_TUNE, rng)
                acc = evaluate(X_tune, y_tune, w0, bias, V, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
    print(f"Best tuning acc: {best_acc:.4f}, params: {best_params}", file=sys.stderr)
    k, lr, l2 = best_params
    # Retrain on full data
    w0, bias, V = train_fm(X, y, k, lr, l2, MAX_EPOCHS_FULL, rng)
    # Write weights
    # Format: magic, d, k, C, w0, bias[d][256], V[d][256][k]
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += bias.astype("<f4").tobytes()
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
    if (C != 2 || k <= 0 || d <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *bias = p + 1;
    const float *V = bias + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * k);
    float *sum_v_sq = (float *)malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float score = w0;
        for (int l = 0; l < k; l++) { sum_v[l] = 0.0f; sum_v_sq[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *bias_j = bias + (long)j * 256;
            const float *V_j = V + ((long)j * 256 + v) * k;
            score += bias_j[v];
            for (int l = 0; l < k; l++) {
                float val = V_j[l];
                sum_v[l] += val;
                sum_v_sq[l] += val * val;
            }
        }
        for (int l = 0; l < k; l++) {
            score += 0.5f * (sum_v[l] * sum_v[l] - sum_v_sq[l]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v);
    free(sum_v_sq);
    return 0;
}
```