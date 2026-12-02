```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: Adult has strong feature interactions (e.g., education×occupation, capital-gain×hours). FM captures pairwise interactions via low-rank factors, improving over linear models while keeping inference O(k·d) per item (d=14, k=8 → ~1000 FLOPs). It is not in the existing families (no FM, no field-aware FM).
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1500 Ir/item without accuracy gain.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)

def forward_batch(xb, linear_weight, V, bias):
    """xb: (B, d) uint8. Returns scores (B, C), and caches for backward."""
    B, d = xb.shape
    C = bias.shape[0]
    k = V.shape[3]
    # Linear term: (B, C)
    lin = np.zeros((B, C), dtype=np.float32)
    for j in range(d):
        lin += linear_weight[j, xb[:, j], :]   # (B, C)
    # FM term per class
    fm = np.zeros((B, C), dtype=np.float32)
    # For each class and factor, compute sum_V and sum_V_sq
    for c in range(C):
        sum_V = np.zeros((B, k), dtype=np.float32)
        sum_V_sq = np.zeros((B, k), dtype=np.float32)
        for j in range(d):
            v = V[j, xb[:, j], c, :]   # (B, k)
            sum_V += v
            sum_V_sq += v * v
        fm[:, c] = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
    scores = lin + fm + bias
    return scores, (lin, fm)

def backward_batch(xb, yb, scores, linear_weight, V, bias, l2):
    B, d = xb.shape
    C = bias.shape[0]
    k = V.shape[3]
    # Softmax gradient
    probs = softmax(scores)
    probs[np.arange(B), yb] -= 1.0
    probs /= B   # (B, C)
    # Gradients
    grad_linear = np.zeros_like(linear_weight)
    grad_V = np.zeros_like(V)
    grad_bias = np.zeros_like(bias)
    # Linear gradient
    for j in range(d):
        for c in range(C):
            grad_linear[j, xb[:, j], c] += probs[:, c]
    # FM gradient
    for c in range(C):
        # For each factor f, we need sum_V[f] per example
        sum_V = np.zeros((B, k), dtype=np.float32)
        for j in range(d):
            sum_V += V[j, xb[:, j], c, :]
        # For each feature j, gradient w.r.t V[j, v, c, f] is probs[:,c] * (sum_V[:,f] - V[j, v, c, f])
        for j in range(d):
            vj = xb[:, j]
            V_jvc = V[j, vj, c, :]   # (B, k)
            grad = probs[:, c, None] * (sum_V - V_jvc)   # (B, k)
            for f in range(k):
                np.add.at(grad_V[j, vj, c, f], np.arange(B), grad[:, f])
    grad_bias += probs.sum(axis=0)
    # L2 regularization
    grad_linear += l2 * linear_weight
    grad_V += l2 * V
    return grad_linear, grad_V, grad_bias

def adam_update(param, grad, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    m[:] = beta1 * m + (1 - beta1) * grad
    v[:] = beta2 * v + (1 - beta2) * (grad * grad)
    m_hat = m / (1 - beta1 ** t)
    v_hat = v / (1 - beta2 ** t)
    param -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(X, y, linear_weight, V, bias):
    B = X.shape[0]
    scores, _ = forward_batch(X, linear_weight, V, bias)
    preds = scores.argmax(axis=1)
    return (preds == y).mean()

def train_model(X, y, d, C, k, lr, l2, epochs, batch_size=64, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    # Initialize
    linear_weight = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, C, k)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)
    # Adam state
    m_lin = np.zeros_like(linear_weight)
    v_lin = np.zeros_like(linear_weight)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    m_b = np.zeros_like(bias)
    v_b = np.zeros_like(bias)
    t = 0
    n = X.shape[0]
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            xb = X[idx]
            yb = y[idx]
            scores, _ = forward_batch(xb, linear_weight, V, bias)
            grad_linear, grad_V, grad_bias = backward_batch(xb, yb, scores, linear_weight, V, bias, l2)
            t += 1
            adam_update(linear_weight, grad_linear, m_lin, v_lin, t, lr)
            adam_update(V, grad_V, m_V, v_V, t, lr)
            adam_update(bias, grad_bias, m_b, v_b, t, lr)
    return linear_weight, V, bias

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # Split last 20% for validation
    val_start = int(n * 0.8)
    X_train, X_val = X[:val_start], X[val_start:]
    y_train, y_val = y[:val_start], y[val_start:]

    # Hyperparameter grid (small for speed)
    best_acc = -1.0
    best_params = None
    best_model = None
    rng = np.random.default_rng(SEED)

    for k in [4, 8, 16]:
        for lr in [0.01, 0.03, 0.1]:
            for l2 in [1e-4, 1e-3, 1e-5]:
                for epochs in [10, 20, 30]:
                    lin_w, V_w, b_w = train_model(X_train, y_train, d, C, k, lr, l2, epochs, rng=rng)
                    acc = evaluate(X_val, y_val, lin_w, V_w, b_w)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (k, lr, l2, epochs)
                        best_model = (lin_w.copy(), V_w.copy(), b_w.copy())

    # Retrain on full data with best params
    k, lr, l2, epochs = best_params
    linear_weight, V, bias = train_model(X, y, d, C, k, lr, l2, epochs, rng=rng)

    # Write weights.bin
    magic = 0x314C4D46  # "FML1" little-endian
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, d, k, C))
        f.write(linear_weight.astype("<f4").tobytes())
        f.write(V.astype("<f4").tobytes())
        f.write(bias.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * weights.bin format:
 *   int32 magic = 0x314C4D46 ("FML1")
 *   int32 d, k, C
 *   float32 linear_weight[d][256][C]
 *   float32 V[d][256][C][k]
 *   float32 bias[C]
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (feature indices 0..255). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x314C4D46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * k + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *linear_weight = (const float *)(hd + 4);
    const float *V = linear_weight + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * C * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_V = malloc(sizeof(float) * k);
    float *sum_V_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Initialize scores with bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Linear term
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lw = linear_weight + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += lw[c];
        }

        // FM term per class
        for (int c = 0; c < C; c++) {
            // Zero accumulators
            for (int f = 0; f < k; f++) { sum_V[f] = 0.0f; sum_V_sq[f] = 0.0f; }
            // Accumulate over features
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                const float *V_ptr = V + (((long)j * 256 + v) * C + c) * k;
                for (int f = 0; f < k; f++) {
                    float val = V_ptr[f];
                    sum_V[f] += val;
                    sum_V_sq[f] += val * val;
                }
            }
            // Add 0.5 * (sum_V^2 - sum_V_sq)
            for (int f = 0; f < k; f++) scores[c] += 0.5f * (sum_V[f] * sum_V[f] - sum_V_sq[f]);
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```