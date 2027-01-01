```hypothesis
Family: label-tsfeat (time-series features + small MLP).  
Why: The anomaly types (spike, level shift, frequency change) manifest in statistical properties of the 64-sample window. Hand-crafted features (mean, std, differences, autocorrelation, zero-crossings, peaks, energy, moments, entropy) capture these patterns more efficiently than per-byte linear weights. A 16-unit ReLU MLP on 20 features adds nonlinearity with minimal compute.  
Failure: Dev accuracy ≤ label-linear, or instructions/item > label-linear without accuracy gain.
```

```python
"""label-tsfeat: time-series feature extraction + small MLP for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
H = 16            # hidden units (0 = linear)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Feature count (must match infer.c)
F = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32"""
    n = X_bytes.shape[0]
    # Dequantize to [-4, 4] as per card: (x+4)/8*255 -> x = byte/255*8 - 4
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)
    feats = np.zeros((n, F), dtype=np.float32)

    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: min
    feats[:, 2] = x.min(axis=1)
    # 3: max
    feats[:, 3] = x.max(axis=1)
    # 4: range
    feats[:, 4] = feats[:, 3] - feats[:, 2]

    # First differences
    diff1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    # 5: mean absolute diff
    feats[:, 5] = np.abs(diff1).mean(axis=1)
    # 6: std diff
    feats[:, 6] = diff1.std(axis=1)
    # 7: max diff (positive spike)
    feats[:, 7] = diff1.max(axis=1)
    # 8: min diff (negative spike)
    feats[:, 8] = diff1.min(axis=1)

    # Second differences
    diff2 = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]  # (n, 62)
    # 9: mean second diff
    feats[:, 9] = diff2.mean(axis=1)
    # 10: std second diff
    feats[:, 10] = diff2.std(axis=1)

    # Autocorrelation at lag 1 and 2
    xc = x - feats[:, 0:1]  # centered
    var = (xc * xc).sum(axis=1) + 1e-8
    # 11: lag-1 autocorr
    feats[:, 11] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / var
    # 12: lag-2 autocorr
    feats[:, 12] = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / var

    # 13: zero-crossing rate (on centered signal)
    signs = np.sign(xc)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    feats[:, 13] = zc / 63.0

    # 14: number of peaks (local maxima)
    peaks = ((x[:, 1:-1] > x[:, :-2]) & (x[:, 1:-1] > x[:, 2:])).sum(axis=1)
    feats[:, 14] = peaks.astype(np.float32)

    # 15: energy (sum of squares)
    feats[:, 15] = (x * x).sum(axis=1)

    # 16: skewness, 17: excess kurtosis
    std = feats[:, 1:2] + 1e-8
    centered = xc
    m3 = (centered ** 3).mean(axis=1)
    m4 = (centered ** 4).mean(axis=1)
    feats[:, 16] = m3 / (std ** 3)
    feats[:, 17] = m4 / (std ** 4) - 3.0

    # 18: entropy of byte values (16 bins)
    hist = np.zeros((n, 16), dtype=np.float32)
    for b in range(16):
        lo, hi = b * 16, (b + 1) * 16
        hist[:, b] = ((X_bytes >= lo) & (X_bytes < hi)).sum(axis=1)
    p = hist / 64.0
    ent = -(p * np.log2(p + 1e-12)).sum(axis=1)
    feats[:, 18] = ent

    # 19: center sample (index 32)
    feats[:, 19] = x[:, 32]

    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Feature extraction
    Z = compute_features(X_bytes)          # (n, F)
    n, f = Z.shape
    assert f == F

    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((F, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights.bin: magic, F, H, C, then arrays in float32 little-endian
    magic = 0x54534631  # 'TSF1'
    out = struct.pack("<4i", magic, F, H, C)
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat infer.c: reads weights.bin, computes 20 features per 64-byte window,
 * runs small MLP (or linear), outputs class byte per record. */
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

/* Compute 20 features from 64 uint8 bytes (dequantized to [-4,4]) */
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    float var = 0.0f, minv = x[0], maxv = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    float std = sqrtf(var / 64.0f + 1e-8f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;

    /* first differences */
    float sum_abs_d1 = 0.0f, sum_d1 = 0.0f, sum_d1_sq = 0.0f;
    float max_d1 = -1e9f, min_d1 = 1e9f;
    for (int i = 0; i < 63; i++) {
        float d = x[i+1] - x[i];
        sum_abs_d1 += fabsf(d);
        sum_d1 += d;
        sum_d1_sq += d * d;
        if (d > max_d1) max_d1 = d;
        if (d < min_d1) min_d1 = d;
    }
    float mean_d1 = sum_d1 / 63.0f;
    feat[5] = sum_abs_d1 / 63.0f;
    feat[6] = sqrtf(sum_d1_sq / 63.0f - mean_d1 * mean_d1 + 1e-8f);
    feat[7] = max_d1;
    feat[8] = min_d1;

    /* second differences */
    float sum_d2 = 0.0f, sum_d2_sq = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = x[i+2] - 2.0f * x[i+1] + x[i];
        sum_d2 += d;
        sum_d2_sq += d * d;
    }
    float mean_d2 = sum_d2 / 62.0f;
    feat[9] = mean_d2;
    feat[10] = sqrtf(sum_d2_sq / 62.0f - mean_d2 * mean_d2 + 1e-8f);

    /* autocorrelation lag 1 and 2 */
    float ac1 = 0.0f, ac2 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += (x[i] - mean) * (x[i+1] - mean);
    for (int i = 0; i < 62; i++) ac2 += (x[i] - mean) * (x[i+2] - mean);
    feat[11] = ac1 / (var + 1e-8f);
    feat[12] = ac2 / (var + 1e-8f);

    /* zero-crossing rate */
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        float a = x[i] - mean, b = x[i+1] - mean;
        if ((a > 0 && b < 0) || (a < 0 && b > 0)) zc++;
    }
    feat[13] = zc / 63.0f;

    /* peak count */
    int peaks = 0;
    for (int i = 1; i < 63; i++)
        if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;
    feat[14] = (float)peaks;

    /* energy */
    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += x[i] * x[i];
    feat[15] = energy;

    /* skewness and kurtosis */
    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        float d2 = d * d;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m3 /= 64.0f; m4 /= 64.0f;
    float std3 = std * std * std;
    float std4 = std3 * std;
    feat[16] = m3 / (std3 + 1e-8f);
    feat[17] = m4 / (std4 + 1e-8f) - 3.0f;

    /* entropy of byte values (16 bins) */
    int hist[16] = {0};
    for (int i = 0; i < 64; i++) hist[bytes[i] >> 4]++;
    float ent = 0.0f;
    for (int b = 0; b < 16; b++) {
        float p = hist[b] / 64.0f;
        if (p > 0) ent -= p * log2f(p);
    }
    feat[18] = ent;

    /* center sample */
    feat[19] = x[32];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 20 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4 * ( (size_t)F * (H ? H : C) + (H ? H : C) + (H ? (size_t)H * C + C : 0) );
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *W1 = p; p += (size_t)F * (H ? H : C);
    const float *b1 = p; p += (H ? H : C);
    const float *W2 = H ? p : NULL; if (H) p += (size_t)H * C;
    const float *b2 = H ? p : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);

        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[(size_t)f * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[(size_t)f * C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```