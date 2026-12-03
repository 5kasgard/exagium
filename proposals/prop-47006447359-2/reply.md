```hypothesis
Factorization Machine (FM) with low-rank interactions: adds pairwise feature interactions via 4‑dim latent vectors.
Adult has 14 mixed ordinal/categorical fields; FM captures cross‑field effects (e.g., education×occupation) that linear models miss.
If dev accuracy ≤ label‑linear (0.8524) or inference cost > 2× label‑linear, the family does not justify its complexity.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning split (last 20% of train.in)
K_CHOICES = [2, 4, 8]
LR_CHOICES = [0.01, 0.03, 0.1]
L2_CHOICES = [1e-4, 1e-3]
TUNE_EPOCHS = 10
FULL_EPOCHS = 50
BATCH = 256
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

def fm_forward(X, V, W, b, k):
    """X: (n, d) uint8, V: (d, 256, k), W: (d, 256), b: scalar -> logits (n,)"""
    n, d = X.shape
    linear = np.full(n, b, dtype=np.float32)
    sum_v = np.zeros((n, k), dtype=np.float32)
    sum_v_sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        idx = X[:, j]  # (n,)
        linear += W[j, idx]
        v = V[j, idx]          # (n, k)
        sum_v += v
        sum_v_sq += v * v
    interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    return linear + interaction

def fm_backward(X, y, V, W, b, k, logits, l2):
    """Compute gradients for V, W, b. Returns (grad_V, grad_W, grad_b)."""
    n, d = X.shape
    probs = sigmoid(logits)
    grad_logit = probs - y  # (n,)
    grad_b = np.sum(grad_logit)
    grad_W = np.zeros_like(W)
    grad_V = np.zeros_like(V)
    # Precompute sum_v per sample
    sum_v = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        idx = X[:, j]
        v = V[j, idx]
        sum_v += v
    for j in range(d):
        idx = X[:, j]
        grad_W[j, idx] += grad_logit
        v = V[j, idx]
        grad_v = grad_logit[:, None] * (sum_v - v)  # (n, k)
        # Accumulate into grad_V[j, idx]
        for u in range(k):
            np.add.at(grad_V[j, :, u], idx, grad_v[:, u])
        sum_v -= v  # restore for next j? Actually we need sum_v for each j separately; easier to recompute per j.
    # The above loop incorrectly shares sum_v across j. Let's recompute sum_v per j:
    # We'll do a simpler double loop over features (d=14 small).
    grad_V = np.zeros_like(V)
    grad_W = np.zeros_like(W)
    for i in range(n):
        xi = X[i]
        gl = grad_logit[i]
        grad_b += gl
        # Compute sum_v for this sample
        sv = np.zeros(k, dtype=np.float32)
        for j in range(d):
            sv += V[j, xi[j]]
        for j in range(d):
            v = V[j, xi[j]]
            grad_W[j, xi[j]] += gl
            grad_V[j, xi[j]] += gl * (sv - v)
    # Add L2 regularization
    grad_W += l2 * W
    grad_V += l2 * V
    grad_b += l2 * b
    return grad_V, grad_W, grad_b

def train_fm(X, y, k, lr, l2, epochs, rng):
    n, d = X.shape
    V = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    W = np.zeros((d, 256), dtype=np.float32)
    b = np.float32(0.0)
    # Adam state
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits = fm_forward(Xb, V, W, b, k)
            grad_V, grad_W, grad_b = fm_backward(Xb, yb, V, W, b, k, logits, l2)
            t += 1
            # Adam update
            for param, grad, m, v in [(V, grad_V, m_V, v_V), (W, grad_W, m_W, v_W)]:
                m *= beta1; m += (1-beta1) * grad
                v *= beta2; v += (1-beta2) * grad * grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # bias
            m_b = beta1 * m_b + (1-beta1) * grad_b
            v_b = beta2 * v_b + (1-beta2) * grad_b * grad_b
            m_hat_b = m_b / (1 - beta1**t)
            v_hat_b = v_b / (1 - beta2**t)
            b -= lr * m_hat_b / (np.sqrt(v_hat_b) + eps)
    return V, W, b

def accuracy(X, y, V, W, b, k):
    logits = fm_forward(X, V, W, b, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_model = None

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                V, W, b = train_fm(X_train, y_train, k, lr, l2, TUNE_EPOCHS, rng)
                acc = accuracy(X_val, y_val, V, W, b, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (V.copy(), W.copy(), b)

    k, lr, l2 = best_params
    # Retrain on full data
    V, W, b = train_fm(X, y, k, lr, l2, FULL_EPOCHS, rng)

    # Write weights.bin
    magic = 0x464D0001
    d = X.shape[1]
    C = card["classes"]
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([b], dtype=np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += V.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear = bias;
        for (int u = 0; u < k; u++) { sum_v[u] = 0.0f; sum_v_sq[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long idx = (long)j * 256 + v;
            linear += W[idx];
            const float *vec = V + idx * k;
            for (int u = 0; u < k; u++) {
                float val = vec[u];
                sum_v[u] += val;
                sum_v_sq[u] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int u = 0; u < k; u++) interaction += sum_v[u] * sum_v[u] - sum_v_sq[u];
        interaction *= 0.5f;
        float logit = linear + interaction;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```