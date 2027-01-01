```hypothesis
Family: anomstat. Uses 11 handcrafted statistical features (mean, std, max, min, range, MAD, autocorr1, autocorr2, zero-crossings, max-diff, high-frequency energy) extracted from the 64-sample window, followed by a logistic regression (linear) classifier. Features are chosen to capture spike, level-shift, and frequency-change anomalies. Training uses a validation split (last 20%) for hyperparameter selection (lr, L2, epochs) then retrains on all data. Expected to beat label-linear (0.9695) by capturing non-linear anomaly signatures with minimal inference cost (~2000 instructions/item). Failure would show if linear model on these features cannot separate anomalies (dev accuracy < 0.97).
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for validation
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
MAX_EPOCHS = 100
BATCH = 64
SAMPLES_PER_EPOCH = 600000  # not used directly, we use epochs

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float32(arr):
    # arr: (n, 64) uint8
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_f32):
    # X_f32: (n, 64) float32
    n = X_f32.shape[0]
    feats = np.zeros((n, 11), dtype=np.float32)
    for i in range(n):
        x = X_f32[i]
        mean = x.mean()
        std = x.std()
        if std == 0:
            std = 1.0
        feats[i, 0] = mean
        feats[i, 1] = std
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        feats[i, 4] = feats[i, 2] - feats[i, 3]  # range
        feats[i, 5] = np.abs(x - mean).mean()    # MAD
        # autocorr lag 1
        xc = x - mean
        feats[i, 6] = (xc[:-1] * xc[1:]).sum() / (64 * std * std)
        # autocorr lag 2
        feats[i, 7] = (xc[:-2] * xc[2:]).sum() / (64 * std * std)
        # zero crossings
        feats[i, 8] = np.sum((xc[:-1] * xc[1:]) < 0)
        # max diff
        feats[i, 9] = np.abs(np.diff(x)).max()
        # high frequency energy (mean squared diff)
        feats[i, 10] = np.mean(np.diff(x) ** 2)
    return feats

def logistic_regression_train(Z, y, C, lr, l2, epochs, batch, rng, verbose=False):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + l2 * W
            grad_b = grad.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def evaluate(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Convert to float32
    X_f32 = bytes_to_float32(X_bytes)

    # Compute features
    feats = compute_features(X_f32)

    # Split: last 20% for validation (by file order)
    val_size = n // 5
    train_feats, val_feats = feats[:-val_size], feats[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    # Standardize features on training set
    feat_mean = train_feats.mean(axis=0)
    feat_std = train_feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    train_feats_std = (train_feats - feat_mean) / feat_std
    val_feats_std = (val_feats - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)

    # Grid search
    best_acc = -1
    best_W = None
    best_b = None
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    best_epochs = 10

    for lr in LR_GRID:
        for l2 in L2_GRID:
            # Train for a few epochs to see validation accuracy
            W, b = logistic_regression_train(train_feats_std, train_y, C, lr, l2, 20, BATCH, rng)
            acc = evaluate(val_feats_std, val_y, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2
                best_W = W.copy()
                best_b = b.copy()

    # Now retrain on full training set with best hyperparameters for more epochs
    full_feats_std = (feats - feat_mean) / feat_std
    W_final, b_final = logistic_regression_train(full_feats_std, y, C, best_lr, best_l2, MAX_EPOCHS, BATCH, rng)

    # Write weights file
    # Magic: 0x414E4F4D ("ANOM")
    # Format: magic (int32), num_features (int32), num_classes (int32),
    # feat_mean[11] (float32), feat_std[11] (float32),
    # W[11*2] (float32 row-major), b[2] (float32)
    magic = 0x414E4F4D
    num_feats = 11
    out = struct.pack("<3i", magic, num_feats, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(weights_out, "wb").write(out)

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_feats = hd[1];
    int C = hd[2];
    if (num_feats != 11 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *feat_mean = (float *)(hd + 3);
    float *feat_std = feat_mean + num_feats;
    float *W = feat_std + num_feats;
    float *b = W + num_feats * C;
    // Validate size
    long expected = 12 + (long)num_feats * 4 * 2 + (long)num_feats * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float32
        float xf[64];
        for (int j = 0; j < 64; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Compute features
        float feats[11];
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float std = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            std += d * d;
        }
        std = sqrtf(std / 64.0f);
        if (std == 0.0f) std = 1.0f;

        float maxv = xf[0], minv = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > maxv) maxv = xf[j];
            if (xf[j] < minv) minv = xf[j];
        }
        feats[0] = mean;
        feats[1] = std;
        feats[2] = maxv;
        feats[3] = minv;
        feats[4] = maxv - minv; // range

        float mad = 0.0f;
        for (int j = 0; j < 64; j++) mad += fabsf(xf[j] - mean);
        feats[5] = mad / 64.0f;

        // autocorr lag 1 and 2
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += (xf[j] - mean) * (xf[j+1] - mean);
        for (int j = 0; j < 62; j++) ac2 += (xf[j] - mean) * (xf[j+2] - mean);
        feats[6] = ac1 / (64.0f * std * std);
        feats[7] = ac2 / (64.0f * std * std);

        // zero crossings
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            if ((xf[j] - mean) * (xf[j+1] - mean) < 0) zc++;
        }
        feats[8] = (float)zc;

        // max diff
        float maxdiff = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(xf[j+1] - xf[j]);
            if (d > maxdiff) maxdiff = d;
        }
        feats[9] = maxdiff;

        // high frequency energy (mean squared diff)
        float hfe = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            hfe += d * d;
        }
        feats[10] = hfe / 64.0f;

        // Standardize
        for (int j = 0; j < 11; j++) {
            feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        }

        // Linear classification
        float scores[2] = {b[0], b[1]};
        for (int j = 0; j < 11; j++) {
            for (int c = 0; c < 2; c++) {
                scores[c] += feats[j] * W[j * 2 + c];
            }
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```