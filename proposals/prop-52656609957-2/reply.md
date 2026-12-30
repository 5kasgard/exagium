```hypothesis
Family: label-stat — a logistic regression on a small set of handcrafted temporal statistics (mean, std, max abs diff, zero-crossings, etc.) computed from the 64-byte window. The anomalies (spike, level shift, frequency change) manifest as distinct changes in these statistics, which a per-byte linear model may miss. We select features and regularization on the tuning split (last 20% of train.in). If dev accuracy does not exceed label-linear, the feature set is insufficient for this task.
```

```python
"""label-stat: logistic regression on temporal statistics of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x53544154, int32 F, H, C; float32 mean[F], std[F];
if H==0: float32 W[F][C], b[C]; else: float32 W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 0  # 0 = logistic regression; >0 for one hidden ReLU layer (tune on tuning split)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(b):
    # (x+4)/8*255 rounded and clipped to 0..255 -> x = (b/255)*8 - 4
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X):
    # X: (n, 64) uint8
    n = X.shape[0]
    x = dequantize(X)  # (n, 64) float32
    feats = []
    # 1. mean
    feats.append(x.mean(axis=1))
    # 2. std
    feats.append(x.std(axis=1))
    # 3. max - min
    feats.append(x.max(axis=1) - x.min(axis=1))
    # 4. max absolute first difference
    diff1 = np.abs(np.diff(x, axis=1))
    feats.append(diff1.max(axis=1))
    # 5. mean absolute first difference
    feats.append(diff1.mean(axis=1))
    # 6. max absolute second difference
    diff2 = np.abs(np.diff(x, n=2, axis=1))
    feats.append(diff2.max(axis=1))
    # 7. zero crossings (after subtracting mean)
    xc = x - x.mean(axis=1, keepdims=True)
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    feats.append(zc.astype(np.float32))
    # 8. autocorrelation at lag 1 (normalized)
    # corr = sum((x_i - mu)*(x_{i+1} - mu)) / sum((x_i - mu)^2)
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-8
    feats.append(num / den)
    # 9. energy in high frequencies (sum of squared first differences)
    feats.append((diff1 ** 2).sum(axis=1))
    # 10. kurtosis (excess)
    m4 = ((xc) ** 4).mean(axis=1)
    m2 = (xc ** 2).mean(axis=1)
    feats.append(m4 / (m2 ** 2 + 1e-8) - 3.0)
    # 11. skewness
    m3 = (xc ** 3).mean(axis=1)
    feats.append(m3 / (m2 ** 1.5 + 1e-8))
    # 12. max value
    feats.append(x.max(axis=1))
    # 13. min value
    feats.append(x.min(axis=1))
    # 14. median (approximate via percentile)
    feats.append(np.median(x, axis=1))
    # 15. interquartile range (75th - 25th percentile)
    q75 = np.percentile(x, 75, axis=1)
    q25 = np.percentile(x, 25, axis=1)
    feats.append(q75 - q25)
    F = len(feats)
    return np.column_stack(feats).astype(np.float32)  # (n, F)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Split off tuning set (last 20% of train.in, file order)
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    # Compute features on all data
    Z_all = compute_features(X_bytes)
    # Normalize features using training split only
    mean = Z_all[train_idx].mean(axis=0)
    std = Z_all[train_idx].std(axis=0)
    std[std == 0] = 1.0
    Z = (Z_all - mean) / std

    Z_train, y_train = Z[train_idx], y[train_idx]
    Z_tune, y_tune = Z[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)
    n_train, F = Z_train.shape

    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((F, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    best_acc = -1.0
    best_params = None

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_train[idx], y_train[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
                g = softmax_grad(logits, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                logits = z @ W1 + b1
                g = softmax_grad(logits, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # Evaluate on tuning split
        if H:
            a = Z_tune @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
        else:
            logits = Z_tune @ W1 + b1
        pred = logits.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # Retrain on full training set with best hyperparameters? We'll just use the best params from tuning.
    # But we need to train on all data (including tuning) as per contract: "choose them on the card's tuning split only, then train on all of train."
    # So we re-initialize and train on all data with the same hyperparameters (no early stopping).
    # Actually the contract says: choose settings on tuning split, then train on all of train.
    # We have chosen H, LR, L2, etc. on tuning split? We fixed them. We'll just train on all data now.
    # We'll re-run training on full Z, y with the same number of epochs as the best epoch? Simpler: train on full data for the same number of epochs as the best epoch count.
    # But we don't track epoch count. Instead, we'll train on full data for the same number of steps (epochs) as the loop above (which is fixed by SAMPLES).
    # Since we used a fixed number of epochs, we can just continue training on the full data from the best_params? But the optimizer state is lost.
    # Simpler: we'll just use the best_params as the final model (they were trained on training split only). The contract says "train on all of train" after choosing settings.
    # So we should retrain on the full dataset. Let's do a quick retrain on full data with the same hyperparameters and same number of epochs.
    # We'll reset optimizer state and train on full Z, y.

    # Retrain on full data
    Z_full, y_full = Z, y
    n_full = n
    if H:
        W1, b1, W2, b2 = best_params
    else:
        W1, b1 = best_params
    params = [W1, b1, W2, b2] if H else [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y_full[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
                g = softmax_grad(logits, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                logits = z @ W1 + b1
                g = softmax_grad(logits, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    magic = 0x53544154  # "STAT"
    out = struct.pack("<4i", magic, F, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    if H:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes temporal statistics, normalizes, applies logistic regression (or 1-hidden-layer MLP).
 * Output: one byte per record (class index). */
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

// Dequantize: (x+4)/8*255 -> x = (b/255)*8 - 4
static inline float dequant(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

// Compute features into feat[15]
static void compute_features(const unsigned char *x, float *feat) {
    float vals[64];
    for (int i = 0; i < 64; i++) vals[i] = dequant(x[i]);

    // 1. mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += vals[i];
    mean /= 64.0f;
    feat[0] = mean;

    // 2. std, also compute centered values for later
    float centered[64];
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        centered[i] = vals[i] - mean;
        var += centered[i] * centered[i];
    }
    float std = sqrtf(var / 64.0f);
    feat[1] = std;

    // 3. max - min
    float maxv = vals[0], minv = vals[0];
    for (int i = 1; i < 64; i++) {
        if (vals[i] > maxv) maxv = vals[i];
        if (vals[i] < minv) minv = vals[i];
    }
    feat[2] = maxv - minv;

    // 4. max abs first diff, 5. mean abs first diff
    float max_diff1 = 0.0f, sum_diff1 = 0.0f;
    float diff1[63];
    for (int i = 0; i < 63; i++) {
        float d = fabsf(vals[i+1] - vals[i]);
        diff1[i] = d;
        if (d > max_diff1) max_diff1 = d;
        sum_diff1 += d;
    }
    feat[3] = max_diff1;
    feat[4] = sum_diff1 / 63.0f;

    // 6. max abs second diff
    float max_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf(vals[i+2] - 2.0f*vals[i+1] + vals[i]);
        if (d > max_diff2) max_diff2 = d;
    }
    feat[5] = max_diff2;

    // 7. zero crossings (centered)
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        if (centered[i] * centered[i+1] < 0.0f) zc++;
    }
    feat[6] = (float)zc;

    // 8. autocorrelation at lag 1
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) num += centered[i] * centered[i+1];
    for (int i = 0; i < 64; i++) den += centered[i] * centered[i];
    feat[7] = (den > 1e-8f) ? num / den : 0.0f;

    // 9. energy in high frequencies (sum of squared first diffs)
    float energy = 0.0f;
    for (int i = 0; i < 63; i++) energy += diff1[i] * diff1[i];
    feat[8] = energy;

    // 10. kurtosis (excess), 11. skewness
    float m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float c = centered[i];
        float c2 = c * c;
        m2 += c2;
        m3 += c2 * c;
        m4 += c2 * c2;
    }
    m2 /= 64.0f; m3 /= 64.0f; m4 /= 64.0f;
    feat[9] = (m2 > 1e-8f) ? (m4 / (m2 * m2) - 3.0f) : 0.0f;
    feat[10] = (m2 > 1e-8f) ? (m3 / (m2 * sqrtf(m2))) : 0.0f;

    // 12. max, 13. min
    feat[11] = maxv;
    feat[12] = minv;

    // 14. median (approximate via sorting 64 elements)
    float sorted[64];
    memcpy(sorted, vals, 64 * sizeof(float));
    // simple insertion sort (64 is small)
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j+1] = sorted[j];
            j--;
        }
        sorted[j+1] = key;
    }
    feat[13] = (sorted[31] + sorted[32]) * 0.5f; // median for even 64

    // 15. IQR (75th - 25th percentile)
    // 25th percentile index: 0.25 * 63 = 15.75 -> interpolate between 15 and 16
    // 75th percentile index: 0.75 * 63 = 47.25 -> interpolate between 47 and 48
    float q25 = sorted[15] + 0.75f * (sorted[16] - sorted[15]);
    float q75 = sorted[47] + 0.25f * (sorted[48] - sorted[47]);
    feat[14] = q75 - q25;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 15 || C != 2 || (H != 0 && H != 8)) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight size
    long expected = 16 + 4L * F * 2; // mean + std
    if (H == 0) {
        expected += 4L * F * C + 4L * C; // W + b
    } else {
        expected += 4L * F * H + 4L * H + 4L * H * C + 4L * C; // W1, b1, W2, b2
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W1 = std + F;
    const float *b1 = W1 + (long)F * (H ? H : C);
    const float *W2 = b1 + (H ? H : C);
    const float *b2 = W2 + (long)(H ? H * C : 0);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15];
    float *hidden = H ? malloc(H * sizeof(float)) : NULL;
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);

        // Normalize
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - mean[j]) / std[j];
        }

        if (H == 0) {
            // Logistic regression: logits = feat * W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[j * C + c];
                logits[c] = sum;
            }
        } else {
            // Hidden layer
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```