```hypothesis
Family: label-dct-linear. Normal windows are noisy sinusoids; anomalies (spike, level shift, frequency change) alter the spectrum. A fixed DCT basis compresses the 64 samples into K low-frequency coefficients that capture the sinusoid's frequency, phase, and DC level, while spikes and shifts appear as energy in higher coefficients. A linear classifier on the first K DCT coefficients (z-scored per coefficient) should separate classes with far fewer parameters than per-byte embeddings. If the sinusoidal structure is not the dominant signal, or if quantization destroys phase information, dev accuracy will not beat label-linear.
```
```python
"""label-dct-linear: DCT features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters chosen on last 20% of train.in (tuning split)
SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K_GRID = [5, 10, 15, 20]   # number of DCT coefficients to keep
MAGIC = 0x4C544344         # "DCTL" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct2(x, K):
    """Type-II DCT of length 64, return first K coefficients. x: (n,64) float32."""
    n = x.shape[0]
    N = 64
    # precompute cosine basis once
    basis = np.empty((K, N), dtype=np.float32)
    for k in range(K):
        basis[k] = np.cos(math.pi * k * (np.arange(N) + 0.5) / N)
    return x @ basis.T   # (n, K)


def train_val_split(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    return X[:-val_size], y[:-val_size], X[-val_size:], y[-val_size:]


def adam_step(params, grads, state, t, lr, l2):
    for i, (p, g) in enumerate(zip(params, grads)):
        g = g + l2 * p
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits. logits: (batch, C)."""
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(y)), y] -= 1.0
    return p / len(y)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # dequantize: (byte/255)*8 - 4
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # split tuning set (last 20%)
    X_tr, y_tr, X_val, y_val = train_val_split(X_float, y)

    best_val_acc = -1.0
    best_K = K_GRID[0]
    best_lr = LR_GRID[0]
    best_params = None
    best_mean = best_std = None

    rng = np.random.default_rng(SEED)

    for K in K_GRID:
        # compute DCT features
        Z_tr = dct2(X_tr, K)
        Z_val = dct2(X_val, K)

        # z-score per coefficient on training set
        mean = Z_tr.mean(axis=0)
        std = Z_tr.std(axis=0) + 1e-8
        Z_tr = (Z_tr - mean) / std
        Z_val = (Z_val - mean) / std

        for lr in LR_GRID:
            # linear model: W (K, C), b (C)
            W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
            b = np.zeros(C, np.float32)
            params = [W, b]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

            n_tr = Z_tr.shape[0]
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
            t = 0
            for _ in range(epochs):
                order = rng.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx = order[s:s + BATCH]
                    z, yy = Z_tr[idx], y_tr[idx]
                    logits = z @ W + b
                    g = softmax_grad(logits, yy)
                    grad_W = z.T @ g
                    grad_b = g.sum(axis=0)
                    t += 1
                    adam_step(params, [grad_W, grad_b], state, t, lr, L2)

            val_logits = Z_val @ W + b
            val_acc = accuracy(val_logits, y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_K = K
                best_lr = lr
                best_params = [W.copy(), b.copy()]
                best_mean = mean.copy()
                best_std = std.copy()

    # retrain on full data with best K, lr
    Z_full = dct2(X_float, best_K)
    mean = Z_full.mean(axis=0)
    std = Z_full.std(axis=0) + 1e-8
    Z_full = (Z_full - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (best_K, C)) * math.sqrt(6.0 / best_K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n_full = Z_full.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g
            grad_b = g.sum(axis=0)
            t += 1
            adam_step(params, [grad_W, grad_b], state, t, best_lr, L2)

    # write weights.bin
    # format: magic, d, K, C, mean[K], std[K], W[K*C], b[C] (all float32 little-endian)
    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dct-linear infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x4C544344) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16 + 4L * (2L * K + (long)K * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + K;
    const float *W    = std + K;          // size K*C
    const float *b    = W + (long)K * C;  // size C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // precompute DCT basis for first K coefficients: cos(pi * k * (n + 0.5) / 64)
    float basis[64][64];   // K up to 64, N=64
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < 64; n++) {
            basis[k][n] = cosf(M_PI * k * (n + 0.5f) / 64.0f);
        }
    }

    float feat[64];   // max K=64
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // dequantize: (byte/255)*8 - 4
        float sample[64];
        for (int j = 0; j < 64; j++) sample[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // DCT-II first K coefficients
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            for (int n = 0; n < 64; n++) sum += sample[n] * basis[kk][n];
            feat[kk] = (sum - mean[kk]) / std[kk];
        }

        // linear classifier
        scores[0] = b[0]; scores[1] = b[1];
        for (int kk = 0; kk < K; kk++) {
            scores[0] += feat[kk] * W[kk * 2 + 0];
            scores[1] += feat[kk] * W[kk * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```