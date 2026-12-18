```hypothesis
Family: label-temporal. Anomalies (spike, level shift, frequency change) manifest in temporal statistics, not per-byte values. We compute 16 hand-crafted features (mean, std, range, diff stats, autocorr, etc.) per 64-sample window, then train a tiny MLP (16→16→2) on them. This captures the physics better than per-byte linear/MLP while keeping inference fast (≈1k ops/item). If dev accuracy ≤ label-linear, the features are insufficient.
```
```python
"""label-temporal: temporal features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic(0x54454D50), d=64, nfeat=16, H=16, C=2; float32 feat_mean[16], feat_std[16], W1[16][16], b1[16], W2[16][2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 16  # hidden units
NFEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8 -> float32 features
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean, 1: std, 2: min, 3: max, 4: range
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    f[:, 4] = f[:, 3] - f[:, 2]
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    adiff = np.abs(diff)
    # 5: mean |diff|, 6: max |diff|, 7: std diff, 8: mean diff
    f[:, 5] = adiff.mean(axis=1)
    f[:, 6] = adiff.max(axis=1)
    f[:, 7] = diff.std(axis=1)
    f[:, 8] = diff.mean(axis=1)
    # 9: zero crossing rate of diff
    zc = ((diff[:, :-1] * diff[:, 1:]) < 0).sum(axis=1) / 62.0
    f[:, 9] = zc
    # 10: autocorr lag 1, 11: autocorr lag 2
    xc = x - x.mean(axis=1, keepdims=True)
    var = (xc * xc).mean(axis=1) + 1e-8
    f[:, 10] = (xc[:, :-1] * xc[:, 1:]).mean(axis=1) / var
    f[:, 11] = (xc[:, :-2] * xc[:, 2:]).mean(axis=1) / var
    # 12: skew, 13: kurtosis (excess)
    m3 = ((xc / np.sqrt(var)[:, None]) ** 3).mean(axis=1)
    m4 = ((xc / np.sqrt(var)[:, None]) ** 4).mean(axis=1)
    f[:, 12] = m3
    f[:, 13] = m4 - 3.0
    # 14: energy in low "freq" (sum of first 8 DFT bins magnitude squared approx via DCT-II first 8)
    # Simple proxy: sum of first 8 DCT coefficients squared (using type-II DCT)
    # We'll use a fixed 8x64 DCT matrix (precomputed) but for simplicity use first 8 DFT via np.fft.rfft
    # But to avoid FFT dependency in inference, use a simpler feature: ratio of high-freq to low-freq energy via diff
    # 14: high freq energy / total energy (adiff^2 sum / xc^2 sum)
    hf = (adiff * adiff).sum(axis=1)
    tf = (xc * xc).sum(axis=1) + 1e-8
    f[:, 14] = hf / tf
    # 15: peak-to-average ratio of |diff|
    f[:, 15] = f[:, 6] / (f[:, 5] + 1e-8)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    F = compute_features(X)  # (n, 16)
    rng = np.random.default_rng(SEED)

    # Normalize features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    n, k = Z.shape  # k = 16
    # Init MLP: k -> H -> C
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, nfeat, H, C, feat_mean[16], feat_std[16], W1[16*16], b1[16], W2[16*2], b2[2]
    magic = 0x54454D50  # "TEMP"
    out = struct.pack("<5i", magic, 64, NFEAT, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal inference: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Output: 1-byte class (0/1). */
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

/* Compute 16 features from 64 uint8 samples (0..255). */
static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0, sum2 = 0;
    float minv = 1e9, maxv = -1e9;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v; sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = sqrtf(var > 0 ? var : 1e-8f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;

    float diff[63], adiff[63];
    float sum_adiff = 0, max_adiff = 0, sum_diff = 0, sum_diff2 = 0;
    for (int i = 0; i < 63; i++) {
        diff[i] = xf[i+1] - xf[i];
        adiff[i] = fabsf(diff[i]);
        sum_adiff += adiff[i];
        sum_diff += diff[i];
        sum_diff2 += diff[i] * diff[i];
        if (adiff[i] > max_adiff) max_adiff = adiff[i];
    }
    feat[5] = sum_adiff / 63.0f;
    feat[6] = max_adiff;
    feat[7] = sqrtf(fmaxf(0, sum_diff2 / 63.0f - (sum_diff/63.0f)*(sum_diff/63.0f)));
    feat[8] = sum_diff / 63.0f;

    int zc = 0;
    for (int i = 0; i < 62; i++) if (diff[i] * diff[i+1] < 0) zc++;
    feat[9] = (float)zc / 62.0f;

    // autocorr lag 1, 2
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float ac1 = 0, ac2 = 0, var_sum = 0;
    for (int i = 0; i < 64; i++) var_sum += xc[i] * xc[i];
    for (int i = 0; i < 63; i++) ac1 += xc[i] * xc[i+1];
    for (int i = 0; i < 62; i++) ac2 += xc[i] * xc[i+2];
    feat[10] = ac1 / (var_sum + 1e-8f);
    feat[11] = ac2 / (var_sum + 1e-8f);

    // skew, kurtosis
    float m3 = 0, m4 = 0;
    float istd = 1.0f / std;
    for (int i = 0; i < 64; i++) {
        float z = xc[i] * istd;
        float z2 = z * z;
        m3 += z2 * z;
        m4 += z2 * z2;
    }
    feat[12] = m3 / 64.0f;
    feat[13] = m4 / 64.0f - 3.0f;

    // high-freq ratio
    float hf = 0;
    for (int i = 0; i < 63; i++) hf += adiff[i] * adiff[i];
    feat[14] = hf / (var_sum + 1e-8f);

    // peak-to-average of |diff|
    feat[15] = max_adiff / (feat[5] + 1e-8f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nfeat = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || nfeat != 16 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: 20 + 4*(16+16 + 16*16 + 16 + 16*2 + 2) = 20 + 4*322 = 1308
    long expected = 20 + 4L * (nfeat + nfeat + nfeat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *feat_mean = (float *)(hd + 5);
    float *feat_std = feat_mean + nfeat;
    float *W1 = feat_std + nfeat;
    float *b1 = W1 + nfeat * H;
    float *W2 = b1 + H;
    float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], h[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < nfeat; j++) z[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        // hidden layer
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < nfeat; j++) sum += z[j] * W1[j * H + u];
            h[u] = sum > 0 ? sum : 0;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```