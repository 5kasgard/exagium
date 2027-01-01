```hypothesis
Family: label-statlog (statistical features + logistic regression).
Why: The anomalies (spikes, level shifts, frequency changes) in 64-sample quantized sinusoids manifest clearly in a few robust statistics: mean (level shift), variance (spike), min/max (spike range), first-difference energy (spike/frequency), zero-crossings (frequency), and lag-1 autocorrelation (frequency). A linear model on these 8 normalized features captures the non-linear signatures far more efficiently than per-byte linear regression, yielding higher accuracy with drastically fewer operations (8 features vs 64×256 lookups).
Failure signal: If dev accuracy does not exceed label-linear (or matches it but with higher CPU cost), the feature set is insufficient or the linear separator is inadequate.
```

```python
"""label-statlog: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (8): mean, variance, min, max, sum|diff|, sum diff^2, zero-crossings, autocorr(1).
All computed in float32; normalized by training-set mean/std; trained with Adam (lr=3e-3, L2=1e-4).
Weights file: magic 0x53544154, n_feat, n_class, feat_mean[8], feat_std[8], W[8,2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
N_FEAT = 8
N_CLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(bytes64):  # bytes64: np.uint8[64] -> float32[8]
    x = bytes64.astype(np.float32)
    n = 64.0
    mean = x.sum() / n
    # variance
    diff = x - mean
    var = (diff * diff).sum() / n
    # min, max
    fmin = x.min()
    fmax = x.max()
    # first differences
    d = x[1:] - x[:-1]
    sum_abs_diff = np.abs(d).sum()
    sum_sq_diff = (d * d).sum()
    # zero crossings of (x - mean)
    centered = diff
    zc = ((centered[:-1] * centered[1:]) < 0).sum()
    # autocorrelation at lag 1
    if var > 0:
        ac = (centered[:-1] * centered[1:]).sum() / (63.0 * var)
    else:
        ac = 0.0
    return np.array([mean, var, fmin, fmax, sum_abs_diff, sum_sq_diff, zc, ac], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features for all training samples
    F = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        F[i] = compute_features(X_bytes[i])

    # Normalize features (mean=0, std=1) using training statistics
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    F_norm = (F - feat_mean) / feat_std

    # Logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = F_norm[idx], y[idx]
            logits = Xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = Xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights file
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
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
 * Computes 8 statistical features per 64-byte record, normalizes, linear classification. */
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

static void compute_features(const unsigned char *bytes64, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)bytes64[i];
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float fmin = x[0], fmax = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < fmin) fmin = x[i];
        if (x[i] > fmax) fmax = x[i];
    }
    float sum_abs_diff = 0.0f, sum_sq_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = x[i] - x[i-1];
        sum_abs_diff += fabsf(d);
        sum_sq_diff += d * d;
    }
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        float c0 = x[i-1] - mean;
        float c1 = x[i] - mean;
        if (c0 * c1 < 0.0f) zc++;
    }
    float ac = 0.0f;
    if (var > 0.0f) {
        float num = 0.0f;
        for (int i = 1; i < 64; i++) {
            num += (x[i-1] - mean) * (x[i] - mean);
        }
        ac = num / (63.0f * var);
    }
    feat[0] = mean;
    feat[1] = var;
    feat[2] = fmin;
    feat[3] = fmax;
    feat[4] = sum_abs_diff;
    feat[5] = sum_sq_diff;
    feat[6] = (float)zc;
    feat[7] = ac;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 8 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 8L * n_feat + 4L * n_feat * n_class + 4L * n_class;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(wbuf + 12);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], feat_norm[8], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 8; j++) feat_norm[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 8; j++) s += feat_norm[j] * W[(long)j * 2 + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```