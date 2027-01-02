```hypothesis
Family: label-statmlp. Compute 10 statistical features from each 64-byte window (mean, std, max|Δ1|, max|Δ2|, mean Δ1, total variation, zero-crossing rate, lag-1 autocorrelation, min, max) and classify with a tiny MLP (10→16 ReLU→2). The features directly target the three anomaly types (spike, level shift, frequency change) while the MLP adds nonlinear separation. Inference cost is ~200 multiply-adds per item. If dev accuracy falls below 0.97 the feature set is insufficient.
```

```python
"""label-statmlp: statistical features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# MLP architecture
FEAT_DIM = 10
HIDDEN = 16
CLASSES = 2

# Training hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

MAGIC = 0x53544D4C  # 'STML'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    x = X.astype(np.float32)  # 0..255
    n = x.shape[0]
    feats = np.zeros((n, FEAT_DIM), dtype=np.float32)
    # 1: mean
    feats[:, 0] = x.mean(axis=1)
    # 2: std
    feats[:, 1] = x.std(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 3: max absolute first diff
    feats[:, 2] = np.abs(d1).max(axis=1)
    # 5: mean first diff (level shift)
    feats[:, 4] = d1.mean(axis=1)
    # 6: total variation (sum of squares of first diff)
    feats[:, 5] = (d1 * d1).sum(axis=1)
    # 7: zero crossing rate of first diff
    signs = np.sign(d1)
    zc = (signs[:, 1:] * signs[:, :-1] < 0).sum(axis=1)
    feats[:, 6] = zc / 62.0
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    # 4: max absolute second diff
    feats[:, 3] = np.abs(d2).max(axis=1)
    # 8: lag-1 autocorrelation
    xc = x - feats[:, 0:1]
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1)
    feats[:, 7] = num / (den + 1e-8)
    # 9: min
    feats[:, 8] = x.min(axis=1)
    # 10: max
    feats[:, 9] = x.max(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == CLASSES

    # Feature extraction
    Z = compute_features(X_bytes)  # (n, FEAT_DIM)
    n, d = Z.shape
    assert d == FEAT_DIM

    rng = np.random.default_rng(SEED)
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # Backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, feat_dim, hidden, classes, then W1, b1, W2, b2 (all float32 little-endian)
    out = struct.pack("<4i", MAGIC, FEAT_DIM, HIDDEN, CLASSES)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statmlp inference: ./infer weights.bin in.rec N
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

/* Compute 10 features from 64 uint8 samples. */
static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    float std = sqrtf(variance > 0 ? variance : 0);
    feat[0] = mean;
    feat[1] = std;
    feat[8] = minv;
    feat[9] = maxv;

    float d1[63];
    float max_abs_d1 = 0.0f, sum_d1 = 0.0f, tv = 0.0f;
    for (int i = 0; i < 63; i++) {
        float diff = (float)x[i + 1] - (float)x[i];
        d1[i] = diff;
        float ad = fabsf(diff);
        if (ad > max_abs_d1) max_abs_d1 = ad;
        sum_d1 += diff;
        tv += diff * diff;
    }
    feat[2] = max_abs_d1;
    feat[4] = sum_d1 / 63.0f;
    feat[5] = tv;

    int zc = 0;
    for (int i = 0; i < 62; i++) {
        if ((d1[i] > 0 && d1[i + 1] < 0) || (d1[i] < 0 && d1[i + 1] > 0))
            zc++;
    }
    feat[6] = zc / 62.0f;

    float d2[62];
    float max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float diff = d1[i + 1] - d1[i];
        d2[i] = diff;
        float ad = fabsf(diff);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    feat[3] = max_abs_d2;

    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) {
        float xc1 = (float)x[i] - mean;
        float xc2 = (float)x[i + 1] - mean;
        num += xc1 * xc2;
        den += xc1 * xc1;
    }
    feat[7] = (den > 1e-8f) ? num / den : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int feat_dim = hd[1], hidden = hd[2], classes = hd[3];
    if (feat_dim != 10 || hidden != 16 || classes != 2) { fprintf(stderr, "bad model dims\n"); return 3; }
    long expected = 16 + 4L * ((long)feat_dim * hidden + hidden + (long)hidden * classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)feat_dim * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float hidden_buf[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);

        // Hidden layer: ReLU(feat * W1 + b1)
        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int f = 0; f < feat_dim; f++)
                sum += feat[f] * W1[(long)f * hidden + h];
            hidden_buf[h] = sum > 0 ? sum : 0;
        }
        // Output layer
        for (int c = 0; c < classes; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++)
                sum += hidden_buf[h] * W2[(long)h * classes + c];
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < classes; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```