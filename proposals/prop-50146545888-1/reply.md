```hypothesis
Family: label-spectral. Anomalies (spike, level shift, frequency change) alter the spectral signature of 64-sample sinusoids. A logistic regression on the power of the first K DFT bins (K tuned on the last 20% of train) captures these changes nonlinearly via magnitude-squared, while remaining extremely fast (O(K*64) per item). If dev accuracy does not exceed label-linear by >0.5%, the spectral features are insufficient for this anomaly mix.
```
```python
"""label-spectral: logistic regression on power of first K DFT bins.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [5, 8, 10, 12, 15, 20]  # tuned on last 20% of train
MAGIC = 0x53504354  # 'SPCT'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped -> x = (byte/255)*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def dft_power_features(X, K):
    """X: (n, 64) float32. Return (n, K) power of first K DFT bins."""
    n = X.shape[0]
    # Use numpy rfft for training (exact match to infer's direct DFT)
    # rfft of 64 real -> 33 complex bins (0..32). We take first K.
    # Power = real^2 + imag^2.
    F = np.fft.rfft(X, n=64, axis=1)  # (n, 33) complex64
    # Take first K bins
    Fk = F[:, :K]
    power = (Fk.real ** 2 + Fk.imag ** 2).astype(np.float32)
    return power


def logistic_train(Z, y, C, rng, epochs):
    """Z: (n, K) features, y: (n,) int labels. Returns W (K, C), b (C)."""
    n, K = Z.shape
    W = np.zeros((K, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)  # (batch, C)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            # Adam
            for param, grad, m, v in [(W, gW, mW, vW), (b, gb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    logits = Z @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Dequantize once
    X = dequantize(X_bytes)

    # Split: last 20% for tuning (by file order)
    tune_start = int(n * 0.8)
    X_train, X_tune = X[:tune_start], X[tune_start:]
    y_train, y_tune = y[:tune_start], y[tune_start:]

    rng = np.random.default_rng(SEED)

    best_K, best_acc = None, -1.0
    best_W, best_b = None, None

    for K in CANDIDATE_K:
        Z_train = dft_power_features(X_train, K)
        Z_tune = dft_power_features(X_tune, K)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
        W, b = logistic_train(Z_train, y_train, C, rng, epochs)
        acc = accuracy(Z_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc, best_K = acc, K
            best_W, best_b = W.copy(), b.copy()

    # Retrain on all data with best_K
    Z_all = dft_power_features(X, best_K)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = logistic_train(Z_all, y, C, rng, epochs)

    # Write weights.bin
    # Format: magic (u32), K (i32), d (i32), C (i32), W[K][C] (f32 row-major), b[C] (f32)
    out = struct.pack("<4i", MAGIC, best_K, d, C)
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-spectral infer: ./infer weights.bin in.rec N
 * Weights: magic 0x53504354, K, d, C, W[K][C] (row-major f32), b[C] (f32).
 * Input record: d bytes (d=64). Dequantize, compute power of first K DFT bins via direct DFT,
 * then logistic regression. Output: one byte class (argmax). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x53504354) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = (int)hd[1], d = (int)hd[2], C = (int)hd[3];
    if (d != 64 || C != 2 || K <= 0 || K > 32) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    float *W = (float *)(wb + 16);
    float *b = (float *)(wb + 16 + (long)K * C * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute cos/sin tables for k=0..K-1, n=0..63 */
    float *cos_t = malloc(sizeof(float) * K * d);
    float *sin_t = malloc(sizeof(float) * K * d);
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < d; n++) {
            float angle = 2.0f * M_PI * k * n / d;
            cos_t[k * d + n] = cosf(angle);
            sin_t[k * d + n] = sinf(angle);
        }
    }

    float *feat = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Dequantize and compute DFT power for first K bins */
        for (int kk = 0; kk < K; kk++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < d; n++) {
                float xf = (xi[n] / 255.0f) * 8.0f - 4.0f;
                re += xf * cos_t[kk * d + n];
                im += xf * sin_t[kk * d + n];
            }
            feat[kk] = re * re + im * im;  /* power */
        }

        /* Logistic regression: logits = feat @ W + b */
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int kk = 0; kk < K; kk++) sum += feat[kk] * W[kk * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```