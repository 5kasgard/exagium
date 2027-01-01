```hypothesis
The label-dft family uses DFT magnitudes as features, capturing frequency-domain characteristics of the sinusoidal signal. Anomalies (spikes, level shifts, frequency changes) alter the spectral profile, making them linearly separable in the frequency domain. This should outperform label-linear which operates in the time domain and may require more complex non-linearities to detect frequency changes. If the anomalies are not sufficiently characterized by spectral magnitudes (e.g., spikes are too localized), accuracy may not improve.
```

```python
"""label-dft: linear classifier on DFT magnitudes for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
K_CHOICES = [8, 16, 32]          # number of DFT bins (0..K-1)
L2_CHOICES = [1e-4, 1e-3, 1e-2]  # L2 regularization
SEED = 1
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dft_features(X, K):
    """X: (n, d) uint8 -> (n, K) float32 magnitudes of first K DFT bins."""
    n, d = X.shape
    k_idx = np.arange(K, dtype=np.float32).reshape(-1, 1)
    n_idx = np.arange(d, dtype=np.float32).reshape(1, -1)
    cos_table = np.cos(2 * np.pi * k_idx * n_idx / d, dtype=np.float32)
    sin_table = np.sin(2 * np.pi * k_idx * n_idx / d, dtype=np.float32)
    Xf = X.astype(np.float32)
    re = Xf @ cos_table.T
    im = Xf @ sin_table.T
    mag = np.sqrt(re * re + im * im, dtype=np.float32)
    return mag


def train_linear(Z, y, C, LR, L2, BATCH, MAX_EPOCHS, SAMPLES, seed):
    """Train linear softmax with Adam. Returns W (C, K), b (C)."""
    n, K = Z.shape
    rng = np.random.default_rng(seed)
    W = np.zeros((C, K), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = grad.T @ z + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    logits = Z @ W.T + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # Split: last 20% for tuning
    n = len(X)
    split = n - n // 5
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    best_acc = -1.0
    best_K = None
    best_L2 = None
    best_W = None
    best_b = None

    for K in K_CHOICES:
        Z_tr = dft_features(X_tr, K)
        Z_tune = dft_features(X_tune, K)
        for L2 in L2_CHOICES:
            W, b = train_linear(Z_tr, y_tr, C, LR, L2, BATCH, MAX_EPOCHS, SAMPLES, SEED)
            acc = evaluate(Z_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_L2 = L2
                best_W = W.copy()
                best_b = b.copy()

    # Retrain on all data with best hyperparameters
    Z_all = dft_features(X, best_K)
    best_W, best_b = train_linear(Z_all, y, C, LR, best_L2, BATCH, MAX_EPOCHS, SAMPLES, SEED)

    # Write weights.bin: magic, d, K, C, then W (C*K), b (C) as little-endian float32
    magic = 0x4446544C  # "LDFT"
    header = struct.pack("<4I", magic, d, best_K, C)
    w_bytes = best_W.astype("<f4").tobytes()
    b_bytes = best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w_bytes + b_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-dft inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4446544C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || K > 32 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 * (C * K + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + C * K;

    /* Precompute cos/sin tables for K bins and d=64 */
    float *cos_table = malloc(K * d * sizeof(float));
    float *sin_table = malloc(K * d * sizeof(float));
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < d; n++) {
            float angle = 2.0f * M_PI * k * n / d;
            cos_table[k * d + n] = cosf(angle);
            sin_table[k * d + n] = sinf(angle);
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *mag = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Compute DFT magnitudes for bins 0..K-1 */
        for (int bin = 0; bin < K; bin++) {
            float re = 0.0f, im = 0.0f;
            const float *ct = cos_table + bin * d;
            const float *st = sin_table + bin * d;
            for (int n = 0; n < d; n++) {
                float val = (float)xi[n];
                re += val * ct[n];
                im += val * st[n];
            }
            mag[bin] = sqrtf(re * re + im * im);
        }

        /* Linear classification */
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W + c * K;
            for (int bin = 0; bin < K; bin++) sum += w[bin] * mag[bin];
            scores[c] = sum;
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(cos_table); free(sin_table); free(mag); free(scores);
    if (x) free(x);
    return 0;
}
```