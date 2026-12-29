```hypothesis
We propose a feature-based linear classifier ("feat-spec") that computes statistical and spectral features from the 64-sample window. The anomalies (spike, level shift, frequency change) manifest strongly in these features, making them more informative than raw bytes. A linear model on 20 features (mean, std, min, max of signal and its first/second differences, plus FFT magnitudes at 8 low-frequency bins) should achieve >0.98 accuracy at very low cost (few thousand instructions per item). If accuracy is below 0.97 or cost exceeds 10k instructions, the approach fails.
```

```python
"""Feature-based linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Computes 20 features per 64-byte window: basic stats, diff stats, and 8 FFT magnitudes.
Standardizes features, trains logistic regression with Adam (lr=3e-3, L2=1e-4).
Exports: magic, d=64, F=20, feature means/stds, classifier weights/bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 20  # number of features
MAGIC = 0x46454154  # 'FEAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8 array of length 64
    xf = x.astype(np.float32)
    feats = []
    # signal stats
    feats.append(xf.mean())
    feats.append(xf.std())
    feats.append(xf.min())
    feats.append(xf.max())
    # first differences
    d1 = np.diff(xf)
    feats.append(d1.mean())
    feats.append(d1.std())
    feats.append(d1.min())
    feats.append(d1.max())
    # second differences
    d2 = np.diff(d1)
    feats.append(d2.mean())
    feats.append(d2.std())
    feats.append(d2.min())
    feats.append(d2.max())
    # FFT magnitudes for bins 1..8
    N = 64
    for k in range(1, 9):
        real = 0.0
        imag = 0.0
        for n in range(N):
            angle = -2.0 * np.pi * k * n / N
            real += xf[n] * np.cos(angle)
            imag += xf[n] * np.sin(angle)
        feats.append(np.sqrt(real*real + imag*imag))
    return np.array(feats, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    # load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    # compute features for all samples
    Z = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        Z[i] = compute_features(X_bytes[i])
    # standardize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, F) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max()
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum()
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum()
            # Adam update
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    # write weights file
    # format: magic (i32), d (i32), F (i32), then F*(mean,std) as f32, then W (F f32), b (f32)
    out = struct.pack("<3i", MAGIC, d, F)
    out += np.stack([feat_mean, feat_std], axis=1).astype("<f4").tobytes()  # F x 2
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feature-based linear classifier for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x46454154), d, F, then F*(mean,std), then W[F], b.
 * Each input record is d bytes (64). Output is one byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2];
    if (d != 64 || F != 20) { fprintf(stderr, "unexpected d=%d F=%d\n", d, F); return 3; }
    long expected = 12 + 8L * F + 4L * (F + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[20];
    float xf[64];
    float diff1[63], diff2[62];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // convert to float
        for (int j = 0; j < d; j++) xf[j] = (float)xi[j];
        // signal stats
        float sum = 0.0f, sum2 = 0.0f, mn = 255.0f, mx = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float mean = sum / d;
        float std = sqrtf(sum2/d - mean*mean);
        feats[0] = mean; feats[1] = std; feats[2] = mn; feats[3] = mx;
        // first differences
        for (int j = 0; j < 63; j++) diff1[j] = xf[j+1] - xf[j];
        sum = 0.0f; sum2 = 0.0f; mn = 1e9f; mx = -1e9f;
        for (int j = 0; j < 63; j++) {
            float v = diff1[j];
            sum += v; sum2 += v*v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mean = sum / 63.0f;
        std = sqrtf(sum2/63.0f - mean*mean);
        feats[4] = mean; feats[5] = std; feats[6] = mn; feats[7] = mx;
        // second differences
        for (int j = 0; j < 62; j++) diff2[j] = diff1[j+1] - diff1[j];
        sum = 0.0f; sum2 = 0.0f; mn = 1e9f; mx = -1e9f;
        for (int j = 0; j < 62; j++) {
            float v = diff2[j];
            sum += v; sum2 += v*v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mean = sum / 62.0f;
        std = sqrtf(sum2/62.0f - mean*mean);
        feats[8] = mean; feats[9] = std; feats[10] = mn; feats[11] = mx;
        // FFT magnitudes bins 1..8
        for (int bin = 1; bin <= 8; bin++) {
            float real = 0.0f, imag = 0.0f;
            for (int n = 0; n < 64; n++) {
                float angle = -2.0f * 3.14159265358979323846f * bin * n / 64.0f;
                real += xf[n] * cosf(angle);
                imag += xf[n] * sinf(angle);
            }
            feats[11 + bin] = sqrtf(real*real + imag*imag);
        }
        // standardize and compute logit
        float logit = *b;
        for (int f = 0; f < F; f++) {
            float z = (feats[f] - feat_mean[f]) / feat_std[f];
            logit += z * W[f];
        }
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```