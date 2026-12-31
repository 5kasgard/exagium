```hypothesis
Family: label-spec-linear (spectral features + linear). The 64-sample windows are quantized sinusoids; anomalies are spike, level shift, or frequency change. A linear model on raw bytes cannot easily detect frequency changes. Hand-crafted spectral features (DFT magnitudes at 10 bins, autocorrelation at 4 lags, plus mean, variance, min, max, zero-crossings, peak-to-peak) capture these patterns in 20 dimensions. A linear classifier on top should beat raw-byte linear with far fewer multiply-adds per item. If dev accuracy does not exceed label-linear, the feature set is insufficient.
```
```python
"""label-spec-linear: spectral features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x53464C31  # SFL1
F = 20  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def quant_to_float(b):
    # inverse of (x+4)/8*255 rounded/clipped to 0..255
    return (b.astype(np.float64) / 255.0) * 8.0 - 4.0

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = quant_to_float(X_bytes)  # (n, 64)
    feats = np.zeros((n, F), dtype=np.float64)
    # 0: mean
    feats[:, 0] = X.mean(axis=1)
    # 1: variance
    feats[:, 1] = X.var(axis=1)
    # 2: min
    feats[:, 2] = X.min(axis=1)
    # 3: max
    feats[:, 3] = X.max(axis=1)
    # 4: peak-to-peak
    feats[:, 4] = feats[:, 3] - feats[:, 2]
    # 5: zero crossings (after removing mean)
    Xz = X - X.mean(axis=1, keepdims=True)
    signs = np.sign(Xz)
    # avoid zeros
    signs[signs == 0] = 1
    zc = np.sum(signs[:, 1:] * signs[:, :-1] < 0, axis=1)
    feats[:, 5] = zc
    # 6-15: DFT magnitude squared at bins 1..10 (real DFT, 64 points)
    # Precompute cosine/sine tables
    k = np.arange(1, 11).reshape(1, 10, 1)  # (1,10,1)
    t = np.arange(64).reshape(1, 1, 64)      # (1,1,64)
    cos_table = np.cos(2 * np.pi * k * t / 64)  # (1,10,64)
    sin_table = np.sin(2 * np.pi * k * t / 64)  # (1,10,64)
    # X shape (n,64) -> (n,1,64)
    X_exp = X[:, None, :]
    real = np.sum(X_exp * cos_table, axis=2)  # (n,10)
    imag = np.sum(X_exp * sin_table, axis=2)  # (n,10)
    mag2 = real * real + imag * imag
    feats[:, 6:16] = mag2
    # 16-19: autocorrelation at lags 1,2,3,4
    for lag_idx, lag in enumerate([1, 2, 3, 4]):
        prod = X[:, :-lag] * X[:, lag:]
        feats[:, 16 + lag_idx] = prod.mean(axis=1)
    return feats.astype(np.float32)

def train_linear(Z, y, C, lr, l2, rng):
    n, d = Z.shape
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + l2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def accuracy(Z, y, W, b):
    scores = Z @ W + b
    preds = scores.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # split: last 20% for tuning
    split = n * 4 // 5
    X_train, X_tune = X_bytes[:split], X_bytes[split:]
    y_train, y_tune = y[:split], y[split:]

    # extract features
    Z_train = extract_features(X_train)
    Z_tune = extract_features(X_tune)

    # standardize features using training set
    f_mean = Z_train.mean(axis=0)
    f_std = Z_train.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z_train = (Z_train - f_mean) / f_std
    Z_tune = (Z_tune - f_mean) / f_std

    # grid search
    best_acc = -1
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    best_W = None
    best_b = None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            rng = np.random.default_rng(SEED)
            W, b = train_linear(Z_train, y_train, C, lr, l2, rng)
            acc = accuracy(Z_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2
                best_W, best_b = W.copy(), b.copy()

    # retrain on all data with best hyperparameters
    Z_all = extract_features(X_bytes)
    Z_all = (Z_all - f_mean) / f_std
    rng = np.random.default_rng(SEED)
    W, b = train_linear(Z_all, y, C, best_lr, best_l2, rng)

    # save weights
    # header: magic, d (input bytes), F, C, H=0
    out = struct.pack("<5i", MAGIC, X_bytes.shape[1], F, C, 0)
    # feature means and stds (float32)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    # linear weights
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-spec-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(4), d(4), F(4), C(4), H(4)=0,
 *   f_mean[F](float32), f_std[F](float32), W[F*C](float32), b[C](float32) */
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
    if (nw < 20 || hd[0] != 0x53464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3], H = hd[4];
    if (d != 64 || F != 20 || C != 2 || H != 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 5);
    const float *f_std  = f_mean + F;
    const float *W      = f_std  + F;
    const float *b      = W      + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute cosine/sine tables for DFT bins 1..10
    float cos_table[10][64];
    float sin_table[10][64];
    for (int k = 0; k < 10; k++) {
        for (int t = 0; t < 64; t++) {
            double angle = 2.0 * M_PI * (k + 1) * t / 64.0;
            cos_table[k][t] = cos(angle);
            sin_table[k][t] = sin(angle);
        }
    }

    float X[64];
    float feats[20];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to float: (b/255)*8 - 4
        for (int j = 0; j < 64; j++) {
            X[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Feature extraction
        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += X[j];
        float mean = sum / 64.0f;
        feats[0] = mean;

        // 1: variance
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = X[j] - mean; var += d * d; }
        feats[1] = var / 64.0f;

        // 2: min, 3: max
        float mn = X[0], mx = X[0];
        for (int j = 1; j < 64; j++) {
            if (X[j] < mn) mn = X[j];
            if (X[j] > mx) mx = X[j];
        }
        feats[2] = mn;
        feats[3] = mx;
        // 4: peak-to-peak
        feats[4] = mx - mn;

        // 5: zero crossings (after removing mean)
        int zc = 0;
        float prev = X[0] - mean;
        if (prev == 0.0f) prev = 1.0f;
        for (int j = 1; j < 64; j++) {
            float cur = X[j] - mean;
            if (cur == 0.0f) cur = 1.0f;
            if (cur * prev < 0.0f) zc++;
            prev = cur;
        }
        feats[5] = (float)zc;

        // 6-15: DFT magnitude squared bins 1..10
        for (int bin = 0; bin < 10; bin++) {
            float real = 0.0f, imag = 0.0f;
            for (int t = 0; t < 64; t++) {
                real += X[t] * cos_table[bin][t];
                imag += X[t] * sin_table[bin][t];
            }
            feats[6 + bin] = real * real + imag * imag;
        }

        // 16-19: autocorrelation at lags 1,2,3,4
        for (int lag_idx = 0; lag_idx < 4; lag_idx++) {
            int lag = lag_idx + 1;
            float ac = 0.0f;
            for (int t = 0; t < 64 - lag; t++) {
                ac += X[t] * X[t + lag];
            }
            feats[16 + lag_idx] = ac / (64 - lag);
        }

        // Standardize
        for (int f = 0; f < F; f++) {
            feats[f] = (feats[f] - f_mean[f]) / f_std[f];
        }

        // Linear classification
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float xf = feats[f];
            for (int c = 0; c < C; c++) {
                scores[c] += xf * W[(long)f * C + c];
            }
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```