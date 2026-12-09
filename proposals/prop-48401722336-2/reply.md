```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank factors, which are crucial for tabular data with mixed categorical/numeric columns like Adult. They generalize linear models with O(d*K) inference cost (d=14, K=4) and few parameters, so they should beat label-linear accuracy while staying fast. If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds label-mlp16 (2325 Ir/item), the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
K_CHOICES = [2, 4, 8]  # factor dimensions to try on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, C, d, K, epochs, rng):
    n = X.shape[0]
    # Parameters per class: linear [C, d, 256], factor [C, d, 256, K], bias [C]
    W_lin = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    V_fac = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W_lin, V_fac, bias]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        scores = np.zeros((B, C), np.float32)
        for c in range(C):
            scores[:, c] = bias[c]
            # Linear part
            for j in range(d):
                scores[:, c] += W_lin[c, j, X_batch[:, j]]
            # Factor interaction
            sum_f = np.zeros((B, K), np.float32)
            sum_f_sq = np.zeros((B, K), np.float32)
            for j in range(d):
                fac = V_fac[c, j, X_batch[:, j], :]  # (B, K)
                sum_f += fac
                sum_f_sq += fac * fac
            inter = 0.5 * np.sum(sum_f * sum_f - sum_f_sq, axis=1)
            scores[:, c] += inter
        return scores

    def backward(X_batch, y_batch, scores):
        B = X_batch.shape[0]
        # Softmax cross-entropy gradient
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        dL_dscore = (probs / B).astype(np.float32)  # (B, C)

        grad_W_lin = np.zeros_like(W_lin)
        grad_V_fac = np.zeros_like(V_fac)
        grad_bias = np.zeros_like(bias)

        for c in range(C):
            g = dL_dscore[:, c]  # (B,)
            grad_bias[c] = g.sum()
            # Precompute sum_f for this class
            sum_f = np.zeros((B, K), np.float32)
            for j in range(d):
                sum_f += V_fac[c, j, X_batch[:, j], :]
            # Gradients per feature
            for j in range(d):
                vals = X_batch[:, j]  # (B,)
                # Linear gradient
                np.add.at(grad_W_lin[c, j], vals, g)
                # Factor gradient
                fac = V_fac[c, j, vals, :]  # (B, K)
                # d(inter)/d fac = (sum_f - fac) * g[:, None]
                df = (sum_f - fac) * g[:, None]
                np.add.at(grad_V_fac[c, j], vals, df)
        # L2 regularization
        grad_W_lin += L2 * W_lin
        grad_V_fac += L2 * V_fac
        return [grad_W_lin, grad_V_fac, grad_bias]

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            scores = forward(Xb)
            grads = backward(Xb, yb, scores)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W_lin, V_fac, bias

def eval_acc(X, y, W_lin, V_fac, bias, C, d, K):
    scores = np.zeros((X.shape[0], C), np.float32)
    for c in range(C):
        scores[:, c] = bias[c]
        for j in range(d):
            scores[:, c] += W_lin[c, j, X[:, j]]
        sum_f = np.zeros((X.shape[0], K), np.float32)
        sum_f_sq = np.zeros((X.shape[0], K), np.float32)
        for j in range(d):
            fac = V_fac[c, j, X[:, j], :]
            sum_f += fac
            sum_f_sq += fac * fac
        scores[:, c] += 0.5 * np.sum(sum_f * sum_f - sum_f_sq, axis=1)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning
    n = X.shape[0]
    n_train = int(0.8 * n)
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    # Choose K on validation
    epochs_tune = min(20, math.ceil(SAMPLES / n_train))
    best_K, best_acc = 4, -1.0
    for K in K_CHOICES:
        W_lin, V_fac, bias = train_fm(X_tr, y_tr, C, d, K, epochs_tune, rng)
        acc = eval_acc(X_val, y_val, W_lin, V_fac, bias, C, d, K)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Retrain on full data with best K
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_lin, V_fac, bias = train_fm(X, y, C, d, best_K, epochs_full, rng)

    # Write weights: magic, d, K, C; then linear [C*d*256], factor [C*d*256*K], bias [C]
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, best_K, C)
    # Flatten in order: class, feature, value (and factor dim)
    linear_flat = W_lin.astype("<f4").tobytes()
    factor_flat = V_fac.astype("<f4").tobytes()
    bias_flat = bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + linear_flat + factor_flat + bias_flat)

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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ( (long)C * d * 256 + (long)C * d * 256 * K + C );
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *fac = lin + (long)C * d * 256;
    const float *bias = fac + (long)C * d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(sizeof(float) * K);
    float *sum_f_sq = malloc(sizeof(float) * K);
    float scores[256];  // C <= 256

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int c = 0; c < C; c++) {
            // Linear part
            for (int j = 0; j < d; j++) {
                int idx = ((c * d + j) * 256 + xi[j]);
                scores[c] += lin[idx];
            }
            // Factor interaction
            memset(sum_f, 0, K * sizeof(float));
            memset(sum_f_sq, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                int idx = ((c * d + j) * 256 + xi[j]) * K;
                const float *f = fac + idx;
                for (int kk = 0; kk < K; kk++) {
                    sum_f[kk] += f[kk];
                    sum_f_sq[kk] += f[kk] * f[kk];
                }
            }
            for (int kk = 0; kk < K; kk++) {
                scores[c] += 0.5f * (sum_f[kk] * sum_f[kk] - sum_f_sq[kk]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```