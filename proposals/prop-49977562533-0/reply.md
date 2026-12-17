```hypothesis
Family: label-dctlin (DCT + linear). The 64-sample windows are quantized sinusoids; anomalies (spikes, level shifts, frequency changes) alter the spectral content. A linear classifier on the first K DCT coefficients captures frequency‑domain signatures better than raw bytes. If dev accuracy does not exceed label‑linear, the anomalies are not sufficiently separated in the low‑frequency DCT subspace.
```
```python
"""label-dctlin: DCT features + linear classifier for fixed-size byte windows.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid (tuned on last 20% of train.in)
K_CHOICES = [8, 16, 32]
L2_CHOICES = [1e-4, 1e-3]
SEED, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 64, 600000, 100
MAGIC = 0x4443544C  # "LTCD"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dct_matrix(n):
    """Orthonormal DCT-II matrix of size n x n (float64)."""
    k = np.arange(n, dtype=np.float64)
    n_arr = np.arange(n, dtype=np.float64)
    # cos(pi/n * (n_arr + 0.5) * k)
    arg = np.pi / n * (n_arr[:, None] + 0.5) * k[None, :]
    mat = np.cos(arg)
    scale = np.ones(n, dtype=np.float64)
    scale[0] = 1.0 / np.sqrt(n)
    scale[1:] = np.sqrt(2.0 / n)
    return mat * scale[None, :]  # shape (n, n)

def train_linear(X, y, C, K, L2, rng, epochs, batch):
    """X: (n, K) float32, y: (n,) int64. Returns W (K, C), b (C)."""
    n, k = X.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, yy = X[idx], y[idx]
            # softmax gradient
            logits = x @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = x.T @ grad + L2 * W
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

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64, "This family expects 64-byte windows"

    # Precompute full DCT matrix (float64 for accuracy)
    DCT_full = dct_matrix(d)  # (64, 64)

    # Split: last 20% for tuning
    n = X_bytes.shape[0]
    tune_sz = n // 5
    train_sz = n - tune_sz
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_K = K_CHOICES[0]
    best_L2 = L2_CHOICES[0]

    for K in K_CHOICES:
        DCT_K = DCT_full[:K].astype(np.float32)  # (K, 64)
        X_feat = (X_bytes.astype(np.float32) @ DCT_K.T)  # (n, K)
        for L2 in L2_CHOICES:
            # Train on first train_sz
            W, b = train_linear(X_feat[:train_sz], y[:train_sz], C, K, L2, rng,
                                epochs=min(MAX_EPOCHS, math.ceil(SAMPLES / train_sz)),
                                batch=BATCH)
            # Evaluate on tune split
            logits = X_feat[train_sz:] @ W + b
            preds = logits.argmax(axis=1)
            acc = (preds == y[train_sz:]).mean()
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_L2 = L2

    # Retrain on full data with best hyperparameters
    DCT_best = DCT_full[:best_K].astype(np.float32)
    X_full = (X_bytes.astype(np.float32) @ DCT_best.T)
    W_final, b_final = train_linear(X_full, y, C, best_K, best_L2, rng,
                                    epochs=min(MAX_EPOCHS, math.ceil(SAMPLES / n)),
                                    batch=BATCH)

    # Write weights.bin: magic, d, K, C, then W (K*C float32), b (C float32)
    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-dctlin inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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

/* Compute orthonormal DCT-II matrix for given n (float). */
static void compute_dct(float *dct, int n) {
    const float pi = 3.14159265358979323846f;
    for (int k = 0; k < n; k++) {
        float scale = (k == 0) ? sqrtf(1.0f / n) : sqrtf(2.0f / n);
        for (int i = 0; i < n; i++) {
            float arg = pi / n * (i + 0.5f) * k;
            dct[k * n + i] = scale * cosf(arg);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4443544C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * (K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute DCT matrix (64x64) */
    float dct[64 * 64];
    compute_dct(dct, 64);

    float *dct_coeff = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Convert bytes to float (0..255) and compute first K DCT coefficients */
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            const float *row = dct + kk * 64;
            for (int j = 0; j < d; j++) {
                sum += xi[j] * row[j];
            }
            dct_coeff[kk] = sum;
        }

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int kk = 0; kk < K; kk++) {
                sum += dct_coeff[kk] * W[kk * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(dct_coeff);
    free(scores);
    return 0;
}
```