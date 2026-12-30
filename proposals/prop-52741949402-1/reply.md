```hypothesis
Family: tempfeat (temporal features + logistic regression). The 64-byte windows are quantized sinusoids; anomalies (spikes, level shifts, frequency changes) break temporal regularity. Handcrafted features (mean, variance, autocorrelation, differences, zero-crossings) capture these distortions better than per-byte z-scores. A logistic regression on ~16 features should beat label-linear's 0.9695 at far lower cost (16 mul-adds vs 64). Failure: dev accuracy ≤ 0.9695 or feature computation dominates latency.
```
```python
"""tempfeat: temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (16): mean, var, max, min, range, mad, diff1_l1, diff1_l2, diff2_l2,
acf1, acf2, zcr, skew, kurt, hf_energy, peak_count.
Logistic regression with Adam (lr=3e-3, L2=1e-4), deterministic seed 1.
Exports: int32 magic 0x54464554 ('TFET'), d=64, nfeat=16, C=2;
float32 feat_scale[16], feat_bias[16]; float32 W[16][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x54464554  # 'TFET'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_float(arr):
    # inverse of (x+4)/8*255 rounded: x = (byte/255)*8 - 4
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = bytes_to_float(X_bytes)  # (n, 64)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # 0: mean
    feats[:, 0] = X.mean(axis=1)
    # 1: variance
    feats[:, 1] = X.var(axis=1)
    # 2: max
    feats[:, 2] = X.max(axis=1)
    # 3: min
    feats[:, 3] = X.min(axis=1)
    # 4: range
    feats[:, 4] = feats[:, 2] - feats[:, 3]
    # 5: mean absolute deviation from median
    med = np.median(X, axis=1, keepdims=True)
    feats[:, 5] = np.abs(X - med).mean(axis=1)
    # 6: L1 of first diff (spike energy)
    diff1 = X[:, 1:] - X[:, :-1]
    feats[:, 6] = np.abs(diff1).sum(axis=1)
    # 7: L2 of first diff (roughness)
    feats[:, 7] = np.sqrt((diff1 * diff1).sum(axis=1) + 1e-8)
    # 8: L2 of second diff (curvature / high freq)
    diff2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    feats[:, 8] = np.sqrt((diff2 * diff2).sum(axis=1) + 1e-8)
    # 9: autocorrelation lag 1
    x = X - feats[:, 0:1]
    num1 = (x[:, 1:] * x[:, :-1]).sum(axis=1)
    den = (x * x).sum(axis=1) + 1e-8
    feats[:, 9] = num1 / den
    # 10: autocorrelation lag 2
    num2 = (x[:, 2:] * x[:, :-2]).sum(axis=1)
    feats[:, 10] = num2 / den
    # 11: zero crossing rate
    zc = ((X[:, 1:] * X[:, :-1]) < 0).sum(axis=1)
    feats[:, 11] = zc.astype(np.float32) / 63.0
    # 12: skewness
    std = np.sqrt(feats[:, 1] + 1e-8)
    feats[:, 12] = ((x / std[:, None]) ** 3).mean(axis=1)
    # 13: kurtosis (excess)
    feats[:, 13] = ((x / std[:, None]) ** 4).mean(axis=1) - 3.0
    # 14: high frequency energy (sum of squared 2nd diff normalized)
    feats[:, 14] = (diff2 * diff2).sum(axis=1) / den
    # 15: peak count (local maxima)
    peaks = ((X[:, 1:-1] > X[:, :-2]) & (X[:, 1:-1] > X[:, 2:])).sum(axis=1)
    feats[:, 15] = peaks.astype(np.float32)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    Z = compute_features(X_bytes)  # (n, 16)

    # Standardize features on training set
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    n, k = Z.shape
    assert k == N_FEAT

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, nfeat, C; feat_scale[16], feat_bias[16]; W[16][2], b[2]
    # feat_scale = 1/feat_std, feat_bias = -feat_mean/feat_std so that (x*scale + bias) = standardized
    feat_scale = (1.0 / feat_std).astype(np.float32)
    feat_bias = (-feat_mean / feat_std).astype(np.float32)

    out = struct.pack("<4i", MAGIC, X_bytes.shape[1], N_FEAT, C)
    out += feat_scale.tobytes()
    out += feat_bias.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tempfeat inference: ./infer weights.bin in.rec N
 * Computes 16 temporal features from 64-byte window, applies logistic regression. */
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

// byte to float: (b/255)*8 - 4
static inline float b2f(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54464554) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (nfeat * 2 + (long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_scale = (const float *)(hd + 4);
    const float *feat_bias = feat_scale + nfeat;
    const float *W = feat_bias + nfeat;
    const float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = b2f(xi[j]);

        // Compute 16 features
        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        feat[0] = mean;

        // 1: variance, 2: max, 3: min
        float var = 0.0f, maxv = xf[0], minv = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var += d * d;
            if (xf[j] > maxv) maxv = xf[j];
            if (xf[j] < minv) minv = xf[j];
        }
        var /= 64.0f;
        feat[1] = var;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv; // range

        // 5: MAD from median (approximate with mean for speed)
        float mad = 0.0f;
        for (int j = 0; j < 64; j++) mad += fabsf(xf[j] - mean);
        feat[5] = mad / 64.0f;

        // 6: L1 first diff, 7: L2 first diff, 8: L2 second diff
        float diff1_l1 = 0.0f, diff1_l2 = 0.0f, diff2_l2 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d1 = xf[j] - xf[j-1];
            diff1_l1 += fabsf(d1);
            diff1_l2 += d1 * d1;
        }
        feat[6] = diff1_l1;
        feat[7] = sqrtf(diff1_l2 + 1e-8f);
        for (int j = 2; j < 64; j++) {
            float d2 = xf[j] - 2.0f * xf[j-1] + xf[j-2];
            diff2_l2 += d2 * d2;
        }
        feat[8] = sqrtf(diff2_l2 + 1e-8f);

        // 9: ACF1, 10: ACF2
        float num1 = 0.0f, num2 = 0.0f, den = var * 64.0f + 1e-8f;
        for (int j = 1; j < 64; j++) num1 += (xf[j] - mean) * (xf[j-1] - mean);
        for (int j = 2; j < 64; j++) num2 += (xf[j] - mean) * (xf[j-2] - mean);
        feat[9] = num1 / den;
        feat[10] = num2 / den;

        // 11: zero crossing rate
        int zc = 0;
        for (int j = 1; j < 64; j++) if (xf[j] * xf[j-1] < 0) zc++;
        feat[11] = zc / 63.0f;

        // 12: skewness, 13: kurtosis (excess)
        float std = sqrtf(var + 1e-8f);
        float skew = 0.0f, kurt = 0.0f;
        for (int j = 0; j < 64; j++) {
            float z = (xf[j] - mean) / std;
            float z2 = z * z;
            skew += z * z2;
            kurt += z2 * z2;
        }
        feat[12] = skew / 64.0f;
        feat[13] = kurt / 64.0f - 3.0f;

        // 14: high freq energy
        feat[14] = diff2_l2 / den;

        // 15: peak count
        int peaks = 0;
        for (int j = 1; j < 63; j++) if (xf[j] > xf[j-1] && xf[j] > xf[j+1]) peaks++;
        feat[15] = (float)peaks;

        // Standardize features
        for (int f = 0; f < 16; f++) {
            feat[f] = feat[f] * feat_scale[f] + feat_bias[f];
        }

        // Logistic regression: scores = feat @ W + b
        scores[0] = b[0];
        scores[1] = b[1];
        for (int f = 0; f < 16; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```