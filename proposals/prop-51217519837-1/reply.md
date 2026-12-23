```hypothesis
The label-stat family computes 11 handcrafted statistical features (mean, std, min, max, first/second difference statistics, autocorrelations at lags 1–2, zero‑crossing rate) that directly capture the three anomaly types: spikes (large first differences), level shifts (mean change), and frequency changes (autocorrelation shift). A linear classifier on these 11 features should surpass label‑linear’s accuracy because the features are tailored to the generative process, while using far fewer parameters (11 vs 64) and less compute per item. If dev accuracy does not beat label‑linear, the feature set is insufficient and frequency‑domain features (e.g., Goertzel bins) would be needed.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for validation split
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-5]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 11) float32 features."""
    n = X_bytes.shape[0]
    # Dequantize: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0   # (n, 64)
    feats = np.zeros((n, 11), dtype=np.float32)

    # 0: mean
    feats[:, 0] = X.mean(axis=1)
    # 1: std (population)
    feats[:, 1] = X.std(axis=1, ddof=0)
    # 2: min, 3: max
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)

    # First differences
    diff1 = X[:, 1:] - X[:, :-1]          # (n, 63)
    feats[:, 4] = np.abs(diff1).mean(axis=1)   # mean_abs_diff1
    feats[:, 5] = np.abs(diff1).max(axis=1)    # max_abs_diff1

    # Second differences
    diff2 = X[:, 2:] - 2*X[:, 1:-1] + X[:, :-2]   # (n, 62)
    feats[:, 6] = diff2.mean(axis=1)              # mean_diff2
    feats[:, 7] = np.abs(diff2).max(axis=1)       # max_abs_diff2

    # Autocorrelations
    Xc = X - feats[:, 0:1]               # centered
    var = (Xc**2).sum(axis=1)            # sum of squares
    cov1 = (Xc[:, 1:] * Xc[:, :-1]).sum(axis=1)
    cov2 = (Xc[:, 2:] * Xc[:, :-2]).sum(axis=1)
    feats[:, 8] = np.where(var > 0, cov1 / var, 0.0)   # lag1
    feats[:, 9] = np.where(var > 0, cov2 / var, 0.0)   # lag2

    # Zero‑crossing rate of centered signal
    signs = np.sign(Xc)
    zc = (signs[:, 1:] * signs[:, :-1] < 0).sum(axis=1)
    feats[:, 10] = zc / 63.0

    return feats

def train_linear(Z, y, C, lr, l2, rng, epochs, batch):
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + l2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return W, b

def evaluate(Z, y, W, b):
    S = Z @ W + b
    pred = S.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X_bytes)

    # Validation split: last 20% of train.in (file order)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    X_train, y_train = X_bytes[train_idx], y[train_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    feats_train = compute_features(X_train)
    feats_val = compute_features(X_val)

    # Normalize features using training statistics
    f_mean = feats_train.mean(axis=0)
    f_std = feats_train.std(axis=0) + 1e-6
    Z_train = (feats_train - f_mean) / f_std
    Z_val = (feats_val - f_mean) / f_std

    # Hyperparameter search on validation split
    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_train)))

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_linear(Z_train, y_train, C, lr, l2, rng, epochs, BATCH)
            acc = evaluate(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    # Retrain on full training set with best hyperparameters
    feats_full = compute_features(X_bytes)
    f_mean_full = feats_full.mean(axis=0)
    f_std_full = feats_full.std(axis=0) + 1e-6
    Z_full = (feats_full - f_mean_full) / f_std_full

    rng = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_full)))
    W_final, b_final = train_linear(Z_full, y, C, best_lr, best_l2, rng, epochs_full, BATCH)

    # Write weights.bin: magic, F, C, f_mean[F], f_std[F], W[F*C], b[C]
    F = Z_full.shape[1]
    magic = 0x53544154  # "STAT"
    out = struct.pack("<3i", magic, F, C)
    out += f_mean_full.astype("<f4").tobytes()
    out += f_std_full.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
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

void compute_features(const unsigned char *bytes, float *feats) {
    // Dequantize: val = (byte / 255.0) * 8.0 - 4.0
    float vals[64];
    for (int i = 0; i < 64; i++) {
        vals[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    // 0: mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += vals[i];
    mean /= 64.0f;
    feats[0] = mean;
    // 1: std (population)
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = vals[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    feats[1] = sqrtf(var);
    // 2: min, 3: max
    float minv = vals[0], maxv = vals[0];
    for (int i = 1; i < 64; i++) {
        if (vals[i] < minv) minv = vals[i];
        if (vals[i] > maxv) maxv = vals[i];
    }
    feats[2] = minv;
    feats[3] = maxv;
    // 4: mean_abs_diff1, 5: max_abs_diff1
    float sum_abs_diff1 = 0.0f;
    float max_abs_diff1 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = vals[i] - vals[i-1];
        float ad = fabsf(d);
        sum_abs_diff1 += ad;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    feats[4] = sum_abs_diff1 / 63.0f;
    feats[5] = max_abs_diff1;
    // 6: mean_diff2, 7: max_abs_diff2
    float sum_diff2 = 0.0f;
    float max_abs_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d = vals[i] - 2.0f*vals[i-1] + vals[i-2];
        sum_diff2 += d;
        float ad = fabsf(d);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    feats[6] = sum_diff2 / 62.0f;
    feats[7] = max_abs_diff2;
    // 8: autocorr_lag1, 9: autocorr_lag2
    float centered[64];
    for (int i = 0; i < 64; i++) centered[i] = vals[i] - mean;
    float var_sum = 0.0f;
    for (int i = 0; i < 64; i++) var_sum += centered[i] * centered[i];
    float cov1 = 0.0f, cov2 = 0.0f;
    for (int i = 1; i < 64; i++) cov1 += centered[i] * centered[i-1];
    for (int i = 2; i < 64; i++) cov2 += centered[i] * centered[i-2];
    if (var_sum > 0.0f) {
        feats[8] = cov1 / var_sum;
        feats[9] = cov2 / var_sum;
    } else {
        feats[8] = 0.0f;
        feats[9] = 0.0f;
    }
    // 10: zero_crossing_rate
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        if (centered[i] * centered[i-1] < 0.0f) zc++;
    }
    feats[10] = zc / 63.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdu = (uint32_t *)wb;
    uint32_t magic = hdu[0];
    if (magic != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = (int)hdu[1];
    int C = (int)hdu[2];
    if (F != 11 || C != 2) { fprintf(stderr, "unexpected F or C\n"); return 3; }
    long expected = 12 + 4L*F + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *f_mean = (float *)(wb + 12);
    float *f_std = f_mean + F;
    float *W = f_std + F;
    float *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[11];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        // Normalize
        for (int j = 0; j < F; j++) {
            feats[j] = (feats[j] - f_mean[j]) / f_std[j];
        }
        // Linear scores
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) {
                s += feats[j] * W[j * C + c];
            }
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```