```hypothesis
The anomaly types (spike, level shift, frequency change) are well captured by a few global statistics of the 64-sample window. A tiny logistic regression on 6 handcrafted features (mean, std, max, min, max absolute diff, mean squared diff) will achieve higher accuracy than label-linear because it focuses on the relevant signal characteristics and has far fewer parameters, reducing overfitting. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-tinyfeat: tiny logistic regression on handcrafted time-series features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
L2_GRID = [1e-3, 1e-4, 1e-5]
LR = 0.01
EPOCHS = 200
BATCH = 256
TUNE_FRAC = 0.2  # last 20% of train.in for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def byte_to_float(b):
    # inverse of (x+4)/8*255 rounded/clipped to 0..255
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    X = byte_to_float(X_bytes)
    n = X.shape[0]
    feats = np.zeros((n, 6), dtype=np.float32)
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.max(axis=1)
    feats[:, 3] = X.min(axis=1)
    diff = np.diff(X, axis=1)
    feats[:, 4] = np.abs(diff).max(axis=1)
    feats[:, 5] = (diff * diff).mean(axis=1)
    return feats

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()

def train_logreg(X, y, l2, rng):
    n, d = X.shape
    w = np.zeros(d, dtype=np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            z = xb @ w + b
            p = sigmoid(z)
            grad = p - yb
            gw = (xb.T @ grad) / len(yb) + l2 * w
            gb = grad.mean()
            t += 1
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_b = beta1 * m_b + (1 - beta1) * gb
            v_b = beta2 * v_b + (1 - beta2) * (gb * gb)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)
    return w, b

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X_bytes.shape[0]
    tune_size = int(n * TUNE_FRAC)
    train_size = n - tune_size

    # compute features for all data
    feats = compute_features(X_bytes)
    # split
    feats_train, feats_tune = feats[:train_size], feats[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    # standardize on training portion
    mean = feats_train.mean(axis=0)
    std = feats_train.std(axis=0)
    std[std == 0] = 1.0
    feats_train_s = (feats_train - mean) / std
    feats_tune_s = (feats_tune - mean) / std

    rng = np.random.default_rng(SEED)
    best_l2, best_acc = None, -1.0
    for l2 in L2_GRID:
        w, b = train_logreg(feats_train_s, y_train, l2, rng)
        z = feats_tune_s @ w + b
        pred = (sigmoid(z) > 0.5).astype(np.int64)
        acc = accuracy(y_tune, pred)
        if acc > best_acc:
            best_acc, best_l2 = acc, l2

    # retrain on full data with best_l2
    feats_full_s = (feats - mean) / std
    rng = np.random.default_rng(SEED)
    w_final, b_final = train_logreg(feats_full_s, y, best_l2, rng)

    # write weights.bin: magic, n_features, mean[6], std[6], w[6], b
    magic = 0x54494E59  # "TINY"
    n_feat = 6
    out = struct.pack("<2i", magic, n_feat)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += w_final.astype("<f4").tobytes()
    out += struct.pack("<f", b_final)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinyfeat infer: ./infer weights.bin in.rec N
 * Computes 6 features per 64-byte window, standardizes, logistic regression. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54494E59) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1];
    if (n_feat != 6) { fprintf(stderr, "expected 6 features\n"); return 3; }
    float *mean = (float *)(hd + 2);
    float *std = mean + 6;
    float *w = std + 6;
    float b = w[6];
    if (nw != 8 + 6*4 + 6*4 + 6*4 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert bytes to float [-4,4]
        float sum = 0.0f, sum_sq = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        float prev = (xi[0] / 255.0f) * 8.0f - 4.0f;
        sum += prev;
        sum_sq += prev * prev;
        if (prev > maxv) maxv = prev;
        if (prev < minv) minv = prev;
        float max_abs_diff = 0.0f;
        float sum_sq_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float cur = (xi[j] / 255.0f) * 8.0f - 4.0f;
            sum += cur;
            sum_sq += cur * cur;
            if (cur > maxv) maxv = cur;
            if (cur < minv) minv = cur;
            float diff = cur - prev;
            float ad = diff >= 0 ? diff : -diff;
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_sq_diff += diff * diff;
            prev = cur;
        }
        float feats[6];
        feats[0] = sum / 64.0f;
        float variance = sum_sq / 64.0f - feats[0] * feats[0];
        feats[1] = variance > 0 ? sqrtf(variance) : 0.0f;
        feats[2] = maxv;
        feats[3] = minv;
        feats[4] = max_abs_diff;
        feats[5] = sum_sq_diff / 63.0f;

        // standardize and compute logit
        float z = b;
        for (int f = 0; f < 6; f++) {
            z += ((feats[f] - mean[f]) / std[f]) * w[f];
        }
        float p = 1.0f / (1.0f + expf(-z));
        out_byte = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```