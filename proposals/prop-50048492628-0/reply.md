```hypothesis
The "label-stat" family extracts 8 statistical features (mean, std, max, min, range, total variation, zero crossings, lag-1 autocorrelation) from each 64-byte window and trains a logistic regression. Anomalies (spikes, level shifts, frequency changes) alter these global statistics more detectably than per-byte patterns, so accuracy should exceed label-linear. Inference is faster: one pass over 64 bytes to compute features, then a tiny dot product (8 features × 2 classes). If dev accuracy does not beat label-linear, the hypothesis fails.
```
```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54415453  # "STAT" little-endian
FEATURE_NAMES = ["mean", "std", "max", "min", "range", "totvar", "zcross", "acorr1"]
F = len(FEATURE_NAMES)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: uint8 array of length 64
    xf = x.astype(np.float32)
    mean = xf.mean()
    std = xf.std()
    mx = xf.max()
    mn = xf.min()
    rng = mx - mn
    diff = np.abs(np.diff(xf))
    totvar = diff.sum()
    centered = xf - mean
    # zero crossings: sign changes in centered
    zcross = np.sum((centered[:-1] * centered[1:]) < 0).astype(np.float32)
    # lag-1 autocorrelation
    if std > 0:
        acorr1 = np.sum(centered[:-1] * centered[1:]) / np.sum(centered * centered)
    else:
        acorr1 = 0.0
    return np.array([mean, std, mx, mn, rng, totvar, zcross, acorr1], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Compute features for all training samples
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = extract_features(X_raw[i])

    # Normalize features (mean 0, std 1) using training statistics
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X_feat - feat_mean) / feat_std

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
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
    # header: magic (u32), F (i32), C (i32)
    # then: feat_mean[F] (f32), feat_std[F] (f32), W[F*C] (f32), b[C] (f32)
    out = struct.pack("<Iii", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes 8 statistical features per 64-byte window, standardizes, logistic regression. */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    int32_t F = *(int32_t*)(wb + 4);
    int32_t C = *(int32_t*)(wb + 8);
    if (magic != 0x54415453 || F != 8 || C != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    size_t expected = 12 + 4 * F * 2 + 4 * (size_t)F * C + 4 * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float*)(wb + 12);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features in float
        float sum = 0.0f, sum2 = 0.0f;
        float mx = xi[0], mn = xi[0];
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v > mx) mx = v;
            if (v < mn) mn = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f);
        float rng = mx - mn;

        float totvar = 0.0f;
        for (int j = 1; j < 64; j++) {
            totvar += fabsf((float)xi[j] - (float)xi[j-1]);
        }

        float zcross = 0.0f;
        for (int j = 0; j < 63; j++) {
            float c1 = (float)xi[j] - mean;
            float c2 = (float)xi[j+1] - mean;
            if (c1 * c2 < 0.0f) zcross += 1.0f;
        }

        float acorr1 = 0.0f;
        if (std > 0.0f) {
            float num = 0.0f, den = sum2;
            for (int j = 0; j < 63; j++) {
                float c1 = (float)xi[j] - mean;
                float c2 = (float)xi[j+1] - mean;
                num += c1 * c2;
            }
            acorr1 = num / den;
        }

        feat[0] = mean; feat[1] = std; feat[2] = mx; feat[3] = mn;
        feat[4] = rng; feat[5] = totvar; feat[6] = zcross; feat[7] = acorr1;

        // standardize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // logistic regression
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < F; f++) {
            scores[0] += feat[f] * W[f * C + 0];
            scores[1] += feat[f] * W[f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```