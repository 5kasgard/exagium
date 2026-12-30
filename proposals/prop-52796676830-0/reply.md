```hypothesis
The anomaly types (spike, level shift, frequency change) produce distinct signatures in window statistics and difference statistics that a per-position linear model cannot capture efficiently. A linear classifier on 20 handcrafted features (mean, std, first/second difference moments, half-window stats) exploits the sinusoidal structure with only 40 weights vs 32k for label-linear, yielding higher accuracy and far lower inference cost. If dev accuracy does not exceed label-linear, the features are insufficient for the variability of normal sinusoids.
```
```python
"""Feature-based linear model for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: 20 statistics per window (moments, diff moments, half-window stats).
Linear model with Adam (seed 1, lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n))).
Weights format: magic 0x414E4F4D, n_feat, n_class; float32 mean[n_feat], std[n_feat], W[n_feat][n_class], b[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
N_FEAT = 20
N_CLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):  # x: uint8[64]
    f = x.astype(np.float32)
    # 1-2: mean, std of whole window
    feats = [f.mean(), f.std()]
    # first differences
    d1 = f[1:] - f[:-1]  # 63
    feats.extend([d1.mean(), d1.std(), d1.max(), d1.min(), np.abs(d1).mean(), np.abs(d1).max()])
    # second differences
    d2 = d1[1:] - d1[:-1]  # 62
    feats.extend([d2.mean(), d2.std(), np.abs(d2).max()])
    # half-window stats
    h = 32
    f1, f2 = f[:h], f[h:]
    feats.extend([f1.mean(), f2.mean(), f1.std(), f2.std(), f1.max(), f2.max(), f1.min(), f2.min()])
    # total variation
    feats.append(np.abs(d1).sum())
    return np.array(feats, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = [np.frombuffer(r, dtype=np.uint8) for r in records(sys.argv[2])]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)
    # Compute features
    F = np.stack([compute_features(x) for x in X_bytes])  # (n, 20)
    # Normalize features
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    Z = (F - mean) / std
    # Train linear model
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Save weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Feature-based linear model for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 64; i++) { sum += f[i]; sum2 += f[i]*f[i]; }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean*mean);
    feat[0] = mean; feat[1] = std;
    // first differences
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = f[i+1] - f[i];
    sum = 0.0f; sum2 = 0.0f; float max_d1 = d1[0], min_d1 = d1[0], sum_abs = 0.0f, max_abs = fabsf(d1[0]);
    for (int i = 0; i < 63; i++) {
        sum += d1[i]; sum2 += d1[i]*d1[i];
        if (d1[i] > max_d1) max_d1 = d1[i];
        if (d1[i] < min_d1) min_d1 = d1[i];
        float ad = fabsf(d1[i]); sum_abs += ad; if (ad > max_abs) max_abs = ad;
    }
    feat[2] = sum / 63.0f;
    feat[3] = sqrtf(sum2 / 63.0f - feat[2]*feat[2]);
    feat[4] = max_d1; feat[5] = min_d1;
    feat[6] = sum_abs / 63.0f; feat[7] = max_abs;
    // second differences
    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    sum = 0.0f; sum2 = 0.0f; max_abs = fabsf(d2[0]);
    for (int i = 0; i < 62; i++) { sum += d2[i]; sum2 += d2[i]*d2[i]; float ad = fabsf(d2[i]); if (ad > max_abs) max_abs = ad; }
    feat[8] = sum / 62.0f;
    feat[9] = sqrtf(sum2 / 62.0f - feat[8]*feat[8]);
    feat[10] = max_abs;
    // half-window stats
    float sum1 = 0.0f, sum12 = 0.0f, max1 = f[0], min1 = f[0];
    float sum2h = 0.0f, sum22 = 0.0f, max2 = f[32], min2 = f[32];
    for (int i = 0; i < 32; i++) {
        sum1 += f[i]; sum12 += f[i]*f[i];
        if (f[i] > max1) max1 = f[i]; if (f[i] < min1) min1 = f[i];
        sum2h += f[i+32]; sum22 += f[i+32]*f[i+32];
        if (f[i+32] > max2) max2 = f[i+32]; if (f[i+32] < min2) min2 = f[i+32];
    }
    feat[11] = sum1 / 32.0f; feat[12] = sum2h / 32.0f;
    feat[13] = sqrtf(sum12 / 32.0f - feat[11]*feat[11]);
    feat[14] = sqrtf(sum22 / 32.0f - feat[12]*feat[12]);
    feat[15] = max1; feat[16] = max2;
    feat[17] = min1; feat[18] = min2;
    // total variation
    feat[19] = sum_abs;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 20 || n_class != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 3);
    const float *std = mean + n_feat;
    const float *W = std + n_feat;
    const float *b = W + n_feat * n_class;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < 2; c++) {
            float acc = b[c];
            for (int j = 0; j < 20; j++) {
                float z = (feat[j] - mean[j]) / std[j];
                acc += z * W[j * 2 + c];
            }
            logits[c] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```