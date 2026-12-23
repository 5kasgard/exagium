```hypothesis
The anomaly types (spike, level shift, frequency change) create distinct signatures in the time series: spikes produce large isolated first/second differences, level shifts cause a sustained offset, and frequency changes alter the local curvature. A linear model on 197 handcrafted features (per-position normalized samples, first/second differences, and global statistics) captures these signatures better than per-position z-scoring alone, while remaining a simple dot product. If dev accuracy does not exceed label-linear by ≥0.5%, the feature set is insufficient for this task.
```
```python
"""Anomaly detection with handcrafted time-series features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'MONA' little-endian
N_FEATURES = 197    # 64 raw + 63 diff1 + 62 diff2 + 4 global + 2 maxabs + 2 tailcounts
N_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(window):
    """window: uint8 array of length 64 -> float32 array of length 197"""
    x = window.astype(np.float32)
    feats = np.empty(N_FEATURES, dtype=np.float32)
    # 0..63: raw samples
    feats[0:64] = x
    # 64..126: first differences
    d1 = x[1:] - x[:-1]
    feats[64:127] = d1
    # 127..188: second differences
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    feats[127:189] = d2
    # 189: mean, 190: std, 191: max, 192: min
    feats[189] = x.mean()
    feats[190] = x.std()
    feats[191] = x.max()
    feats[192] = x.min()
    # 193: max |d1|, 194: max |d2|
    feats[193] = np.abs(d1).max()
    feats[194] = np.abs(d2).max()
    # 195: count > mean+3*std, 196: count < mean-3*std
    mu, sigma = feats[189], feats[190]
    feats[195] = np.sum(x > mu + 3 * sigma)
    feats[196] = np.sum(x < mu - 3 * sigma)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Feature extraction
    Z = np.empty((n, N_FEATURES), dtype=np.float32)
    for i in range(n):
        Z[i] = extract_features(X_bytes[i])

    # Normalize features per column (mean 0, std 1)
    rng = np.random.default_rng(SEED)
    mu = Z.mean(axis=0)
    sigma = Z.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (Z - mu) / sigma

    # Linear model (logistic regression) with Adam
    W = (rng.uniform(-1, 1, (N_FEATURES, N_CLASSES)) * math.sqrt(6.0 / N_FEATURES)).astype(np.float32)
    b = np.zeros(N_CLASSES, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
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

    # Pack weights: magic, n_features, n_classes, mu, sigma, W, b
    out = struct.pack("<3i", MAGIC, N_FEATURES, N_CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Anomaly feature-based linear classifier: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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

static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // 0..63: raw
    for (int i = 0; i < 64; i++) feat[i] = xf[i];
    // 64..126: first differences
    for (int i = 0; i < 63; i++) feat[64 + i] = xf[i + 1] - xf[i];
    // 127..188: second differences
    for (int i = 0; i < 62; i++) feat[127 + i] = xf[i + 2] - 2.0f * xf[i + 1] + xf[i];
    // 189: mean, 190: std, 191: max, 192: min
    float sum = 0.0f, maxv = xf[0], minv = xf[0];
    for (int i = 0; i < 64; i++) {
        sum += xf[i];
        if (xf[i] > maxv) maxv = xf[i];
        if (xf[i] < minv) minv = xf[i];
    }
    float mean = sum / 64.0f;
    feat[189] = mean;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);
    feat[190] = std;
    feat[191] = maxv;
    feat[192] = minv;
    // 193: max |d1|, 194: max |d2|
    float max_d1 = 0.0f, max_d2 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float ad1 = fabsf(feat[64 + i]);
        if (ad1 > max_d1) max_d1 = ad1;
    }
    for (int i = 0; i < 62; i++) {
        float ad2 = fabsf(feat[127 + i]);
        if (ad2 > max_d2) max_d2 = ad2;
    }
    feat[193] = max_d1;
    feat[194] = max_d2;
    // 195: count > mean+3*std, 196: count < mean-3*std
    int cnt_hi = 0, cnt_lo = 0;
    float hi_thresh = mean + 3.0f * std;
    float lo_thresh = mean - 3.0f * std;
    for (int i = 0; i < 64; i++) {
        if (xf[i] > hi_thresh) cnt_hi++;
        if (xf[i] < lo_thresh) cnt_lo++;
    }
    feat[195] = (float)cnt_hi;
    feat[196] = (float)cnt_lo;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 197 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * n_feat * 2 + 4L * n_feat * n_class + 4L * n_class;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 12);
    const float *sigma = mu + n_feat;
    const float *W = sigma + n_feat;
    const float *b = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[197];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        // normalize
        for (int j = 0; j < n_feat; j++) feat[j] = (feat[j] - mu[j]) / sigma[j];
        // linear scores
        scores[0] = b[0]; scores[1] = b[1];
        for (int c = 0; c < n_class; c++) {
            for (int j = 0; j < n_feat; j++) {
                scores[c] += feat[j] * W[(long)j * n_class + c];
            }
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```