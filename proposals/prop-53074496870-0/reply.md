```hypothesis
Family: label-statlog. Extract 10 statistical features per 64-byte window (mean, std, range, mean/max absolute first difference, mean absolute second difference, zero-crossing rate, lag-1 autocorrelation, high/low spike counts) and train a binary logistic regression. This captures temporal anomalies (spikes, level shifts, frequency changes) better than per-position linear models while keeping inference extremely cheap (~200 FLOPs/item). If dev accuracy does not exceed label-linear by ≥0.5%, the feature set is insufficient for this task.
```

```python
"""label-statlog: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
F = 10          # number of features
C = 2           # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (64,) uint8
    xf = x.astype(np.float32)
    n = len(xf)
    mean = xf.mean()
    std = xf.std()
    if std == 0:
        std = 1.0
    rng = xf.max() - xf.min()
    diff1 = np.abs(np.diff(xf))
    mean_abs_diff1 = diff1.mean()
    max_abs_diff1 = diff1.max()
    diff2 = np.abs(xf[2:] - 2*xf[1:-1] + xf[:-2])
    mean_abs_diff2 = diff2.mean() if len(diff2) else 0.0
    # zero-crossing rate of (x - mean)
    centered = xf - mean
    zc = np.sum((centered[:-1] * centered[1:]) < 0) / (n - 1)
    # lag-1 autocorrelation
    if n > 1:
        num = np.sum(centered[:-1] * centered[1:])
        den = np.sum(centered * centered)
        acf1 = num / den if den != 0 else 0.0
    else:
        acf1 = 0.0
    # spike counts beyond 2 std
    high = np.sum(xf > mean + 2*std)
    low = np.sum(xf < mean - 2*std)
    return np.array([mean, std, rng, mean_abs_diff1, max_abs_diff1,
                     mean_abs_diff2, zc, acf1, high, low], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Compute features
    X_feat = np.stack([extract_features(X_raw[i]) for i in range(n)])
    # Standardize features on the whole training set
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Initialize weights and biases
    W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        # logits: (batch, C), y_idx: (batch,)
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W.T + b
            g = softmax_grad(logits, yb)  # (batch, C)
            grad_W = xb.T @ g + L2 * W     # (F, C) -> transpose to (C, F)
            grad_b = g.sum(axis=0)
            grads = [grad_W.T, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights.bin
    # Format: magic(4), n_features(4), n_classes(4), feat_mean[F], feat_std[F], W[C*F], b[C] (all float32 LE)
    magic = 0x53544154  # "STAT"
    out = struct.pack("<3I", magic, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statlog inference: ./infer weights.bin in.rec N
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

/* Compute 10 features from 64 uint8 samples into float feat[10]. */
static void compute_features(const unsigned char *x, float feat[10]) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float min = xf[0], max = xf[0];
    for (int i = 1; i < 64; i++) { if (xf[i] < min) min = xf[i]; if (xf[i] > max) max = xf[i]; }
    float rng = max - min;

    float mean_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(xf[i+1] - xf[i]);
        mean_abs_diff1 += d;
        if (d > max_abs_diff1) max_abs_diff1 = d;
    }
    mean_abs_diff1 /= 63.0f;

    float mean_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf(xf[i+2] - 2.0f*xf[i+1] + xf[i]);
        mean_abs_diff2 += d;
    }
    mean_abs_diff2 /= 62.0f;

    float zc = 0.0f;
    for (int i = 0; i < 63; i++) {
        float a = xf[i] - mean;
        float b = xf[i+1] - mean;
        if (a * b < 0.0f) zc += 1.0f;
    }
    zc /= 63.0f;

    float num_acf = 0.0f, den_acf = 0.0f;
    for (int i = 0; i < 64; i++) {
        float c = xf[i] - mean;
        den_acf += c * c;
        if (i < 63) num_acf += c * (xf[i+1] - mean);
    }
    float acf1 = (den_acf != 0.0f) ? num_acf / den_acf : 0.0f;

    float high = 0.0f, low = 0.0f;
    float thresh_high = mean + 2.0f * std;
    float thresh_low = mean - 2.0f * std;
    for (int i = 0; i < 64; i++) {
        if (xf[i] > thresh_high) high += 1.0f;
        if (xf[i] < thresh_low) low += 1.0f;
    }

    feat[0] = mean;
    feat[1] = std;
    feat[2] = rng;
    feat[3] = mean_abs_diff1;
    feat[4] = max_abs_diff1;
    feat[5] = mean_abs_diff2;
    feat[6] = zc;
    feat[7] = acf1;
    feat[8] = high;
    feat[9] = low;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * F * 2 + 4L * C * F + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(wb + 12);
    float *feat_std = feat_mean + F;
    float *W = feat_std + F;
    float *b = W + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], std_feat[10], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) std_feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += std_feat[j] * W[c * F + j];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```