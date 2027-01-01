```hypothesis
Family: label-temporal. Anomalies (spike, level shift, frequency change) are temporal patterns poorly captured by per-byte independent features. A fixed set of 16 handcrafted temporal features (statistics of values, first/second differences, autocorrelations) fed to a logistic regression should detect these patterns more accurately than label-linear while keeping inference extremely fast (~16 features, one dot product). If dev accuracy does not exceed label-linear, the features are insufficient and a learned temporal model (e.g., 1D CNN) is needed.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
VAL_FRAC = 0.2
L2_CANDIDATES = [1e-4, 1e-3, 1e-2, 1e-1]
LR, BATCH, MAX_EPOCHS = 0.1, 64, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 16) float32 features."""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)  # 0..255
    # Center to reduce magnitude
    X = X - 127.5
    feats = np.zeros((n, 16), dtype=np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)
    # First differences (63)
    d1 = X[:, 1:] - X[:, :-1]
    feats[:, 4] = d1.mean(axis=1)
    feats[:, 5] = d1.std(axis=1)
    feats[:, 6] = d1.min(axis=1)
    feats[:, 7] = d1.max(axis=1)
    # Second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    feats[:, 8] = d2.mean(axis=1)
    feats[:, 9] = d2.std(axis=1)
    feats[:, 10] = d2.min(axis=1)
    feats[:, 11] = d2.max(axis=1)
    # Spike count: samples > mean + 3*std
    thr = feats[:, 0] + 3 * feats[:, 1]
    feats[:, 12] = (X > thr[:, None]).sum(axis=1)
    # Autocorrelations at lag 1,2,3
    for lag, col in [(1, 13), (2, 14), (3, 15)]:
        x1 = X[:, :-lag]
        x2 = X[:, lag:]
        num = (x1 * x2).sum(axis=1) - n * feats[:, 0] * feats[:, 0]  # approx
        den = (n - lag) * feats[:, 1] * feats[:, 1]
        feats[:, col] = np.where(den > 0, num / den, 0.0)
    return feats


def standardize_fit(Z):
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    return mu, sd


def standardize_apply(Z, mu, sd):
    return (Z - mu) / sd


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train_logreg(Z, y, l2, rng):
    n, d = Z.shape
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ w + b
            p = sigmoid(logits)
            grad = p - yy
            gw = (z.T @ grad) / len(idx) + l2 * w
            gb = grad.mean()
            w -= LR * gw
            b -= LR * gb
    return w, b


def accuracy(Z, y, w, b):
    logits = Z @ w + b
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    rng = np.random.default_rng(SEED)
    feats = extract_features(X_bytes)
    Z_train = feats[train_idx]
    Z_val = feats[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    mu, sd = standardize_fit(Z_train)
    Z_train_s = standardize_apply(Z_train, mu, sd)
    Z_val_s = standardize_apply(Z_val, mu, sd)

    best_l2, best_acc = None, -1.0
    for l2 in L2_CANDIDATES:
        w, b = train_logreg(Z_train_s, y_train, l2, rng)
        acc = accuracy(Z_val_s, y_val, w, b)
        if acc > best_acc:
            best_acc, best_l2 = acc, l2

    # Retrain on all data
    Z_all_s = standardize_apply(feats, mu, sd)
    w, b = train_logreg(Z_all_s, y, best_l2, rng)

    # Save weights: magic, n_features, mu[16], sd[16], w[16], b
    magic = 0x54454D50  # 'TEMP'
    out = struct.pack("<2i", magic, 16)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 4 + 4 + 16*4 + 16*4 + 16*4 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x54454D50 || hdr[1] != 16) { fprintf(stderr, "bad weights magic/dim\n"); return 3; }
    const float *mu = (const float *)(hdr + 2);
    const float *sd = mu + 16;
    const float *w  = sd + 16;
    const float *b  = w + 16;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to centered float
        float X[64];
        for (int j = 0; j < 64; j++) X[j] = (float)xi[j] - 127.5f;

        // Mean, std, min, max
        float sum = 0, sum2 = 0, mn = X[0], mx = X[0];
        for (int j = 0; j < 64; j++) { sum += X[j]; sum2 += X[j]*X[j]; if (X[j] < mn) mn = X[j]; if (X[j] > mx) mx = X[j]; }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean*mean;
        float std = variance > 0 ? sqrtf(variance) : 1.0f;
        feat[0] = mean; feat[1] = std; feat[2] = mn; feat[3] = mx;

        // First differences
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = X[j+1] - X[j];
        sum = 0; sum2 = 0; mn = d1[0]; mx = d1[0];
        for (int j = 0; j < 63; j++) { sum += d1[j]; sum2 += d1[j]*d1[j]; if (d1[j] < mn) mn = d1[j]; if (d1[j] > mx) mx = d1[j]; }
        float mean1 = sum / 63.0f;
        float var1 = sum2 / 63.0f - mean1*mean1;
        float std1 = var1 > 0 ? sqrtf(var1) : 1.0f;
        feat[4] = mean1; feat[5] = std1; feat[6] = mn; feat[7] = mx;

        // Second differences
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        sum = 0; sum2 = 0; mn = d2[0]; mx = d2[0];
        for (int j = 0; j < 62; j++) { sum += d2[j]; sum2 += d2[j]*d2[j]; if (d2[j] < mn) mn = d2[j]; if (d2[j] > mx) mx = d2[j]; }
        float mean2 = sum / 62.0f;
        float var2 = sum2 / 62.0f - mean2*mean2;
        float std2 = var2 > 0 ? sqrtf(var2) : 1.0f;
        feat[8] = mean2; feat[9] = std2; feat[10] = mn; feat[11] = mx;

        // Spike count
        float thr = mean + 3.0f * std;
        int spikes = 0;
        for (int j = 0; j < 64; j++) if (X[j] > thr) spikes++;
        feat[12] = (float)spikes;

        // Autocorrelations
        for (int lag = 1; lag <= 3; lag++) {
            float num = 0;
            for (int j = 0; j < 64 - lag; j++) num += X[j] * X[j+lag];
            num -= (64 - lag) * mean * mean;
            float den = (64 - lag) * std * std;
            feat[12 + lag] = (den > 0) ? num / den : 0.0f;
        }

        // Standardize and compute logit
        float logit = *b;
        for (int f = 0; f < 16; f++) {
            float z = (feat[f] - mu[f]) / sd[f];
            logit += z * w[f];
        }
        unsigned char pred = (logit > 0) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```