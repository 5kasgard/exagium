```hypothesis
Family: acfmlp (autocorrelation features + 1-hidden-layer MLP).
Why: The three anomaly types (spike, level shift, frequency change) produce distinct signatures in autocorrelation lags 1-5, difference statistics, and half-window comparisons. A 16-feature vector (mean, std, peak-to-peak, ACF[1..5], |diff1| mean/max/energy, |diff2| mean, zero-crossing rate, level-shift, freq-shift, max-deviation) captures these robustly. A small MLP (16→32→2) on these features should exceed the linear baseline (0.9695) at ~3000 ins/item.
Failure signal: dev accuracy < 0.97 or instruction count > 5000/item.
```
```python
"""acfmlp: autocorrelation features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy, single thread.
Exports: magic 0x4143464D, d=64, F=16, H=32, C=2; float32 W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, H, C = 16, 32, 2
MAGIC = 0x4143464D  # 'ACFM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes64):
    """uint8[64] -> float64[64] in [-4, 4]."""
    return (bytes64.astype(np.float64) / 255.0) * 8.0 - 4.0


def acf(x, max_lag):
    """Autocorrelation at lags 1..max_lag. x is 1D float64, zero-mean assumed."""
    n = len(x)
    var = np.dot(x, x)
    if var == 0:
        return np.zeros(max_lag, np.float64)
    out = np.zeros(max_lag, np.float64)
    for k in range(1, max_lag + 1):
        out[k - 1] = np.dot(x[:n - k], x[k:]) / var
    return out


def features_from_window(x):
    """x: float64[64] -> float64[F]."""
    n = len(x)
    assert n == 64
    mu = x.mean()
    xc = x - mu
    std = xc.std() or 1.0
    ptp = x.max() - x.min()

    # ACF lags 1..5
    ac = acf(xc, 5)

    # First differences
    d1 = np.diff(x)
    ad1 = np.abs(d1)
    mean_ad1 = ad1.mean()
    max_ad1 = ad1.max()
    mean_d1_sq = (d1 * d1).mean()

    # Second differences
    d2 = np.diff(d1)
    mean_ad2 = np.abs(d2).mean()

    # Zero crossing rate of d1
    zc = np.sum((d1[:-1] * d1[1:]) < 0) / (n - 2)

    # Level shift: mean first half - mean second half
    level = x[:32].mean() - x[32:].mean()

    # Frequency change: ACF(1) first half - ACF(1) second half
    xc1 = x[:32] - x[:32].mean()
    xc2 = x[32:] - x[32:].mean()
    var1 = np.dot(xc1, xc1)
    var2 = np.dot(xc2, xc2)
    acf1_1 = np.dot(xc1[:-1], xc1[1:]) / var1 if var1 > 0 else 0.0
    acf1_2 = np.dot(xc2[:-1], xc2[1:]) / var2 if var2 > 0 else 0.0
    freq = acf1_1 - acf1_2

    # Max deviation from mean
    max_dev = np.abs(xc).max()

    return np.array([
        mu, std, ptp,
        ac[0], ac[1], ac[2], ac[3], ac[4],
        mean_ad1, max_ad1, mean_d1_sq,
        mean_ad2,
        zc,
        level, freq,
        max_dev
    ], dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features
    X_feat = np.zeros((n, F), dtype=np.float64)
    for i in range(n):
        x = dequantize(X_bytes[i])
        X_feat[i] = features_from_window(x)

    # Standardize features (per feature)
    mu_f = X_feat.mean(axis=0)
    sd_f = X_feat.std(axis=0)
    sd_f[sd_f == 0] = 1.0
    Z = ((X_feat - mu_f) / sd_f).astype(np.float32)

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = g @ W2.T
            gh[a <= 0] = 0
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0),
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: we need to fold feature standardization into W1/b1
    # Z = (X_feat - mu_f) / sd_f = X_feat * (1/sd_f) - mu_f/sd_f
    # h = relu(Z @ W1 + b1) = relu(X_feat @ (W1/sd_f) + (b1 - mu_f/sd_f @ W1))
    W1_export = (W1 / sd_f.astype(np.float32)[:, None]).astype(np.float32)
    b1_export = (b1 - (mu_f / sd_f).astype(np.float32) @ W1).astype(np.float32)

    out = struct.pack("<5i", MAGIC, 64, F, H, C)
    out += W1_export.astype("<f4").tobytes()
    out += b1_export.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* acfmlp: ./infer weights.bin in.rec N
 * 64-byte windows -> 16 features -> MLP(16->32->2) -> argmax class.
 * Weights: magic 0x4143464D, d, F, H, C; float32 W1[F][H], b1[H], W2[H][C], b2[C]. */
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

/* compute 16 features from 64 dequantized floats (in [-4,4]) */
static void compute_features(const float *x, float *feat) {
    float mu = 0.0f;
    for (int i = 0; i < 64; i++) mu += x[i];
    mu /= 64.0f;

    float var = 0.0f, xmin = x[0], xmax = x[0];
    for (int i = 0; i < 64; i++) {
        float xc = x[i] - mu;
        var += xc * xc;
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    float std = sqrtf(var / 64.0f);
    float ptp = xmax - xmin;

    /* ACF lags 1..5 */
    float ac[5] = {0};
    if (var > 0) {
        for (int k = 1; k <= 5; k++) {
            float sum = 0.0f;
            for (int i = 0; i < 64 - k; i++) sum += (x[i] - mu) * (x[i + k] - mu);
            ac[k - 1] = sum / var;
        }
    }

    /* first differences */
    float d1[63];
    float mean_ad1 = 0.0f, max_ad1 = 0.0f, mean_d1_sq = 0.0f;
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i + 1] - x[i];
        float ad = fabsf(d1[i]);
        mean_ad1 += ad;
        mean_d1_sq += d1[i] * d1[i];
        if (ad > max_ad1) max_ad1 = ad;
    }
    mean_ad1 /= 63.0f;
    mean_d1_sq /= 63.0f;

    /* second differences */
    float mean_ad2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = d1[i + 1] - d1[i];
        mean_ad2 += fabsf(d2);
    }
    mean_ad2 /= 62.0f;

    /* zero crossing rate of d1 */
    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i + 1] < 0) zc++;
    float zcr = (float)zc / 62.0f;

    /* level shift: mean first 32 - mean last 32 */
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += x[i];
    for (int i = 32; i < 64; i++) sum2 += x[i];
    float level = sum1 / 32.0f - sum2 / 32.0f;

    /* freq change: ACF(1) first half - ACF(1) second half */
    float mu1 = sum1 / 32.0f, mu2 = sum2 / 32.0f;
    float var1 = 0.0f, var2 = 0.0f, acf1_1 = 0.0f, acf1_2 = 0.0f;
    for (int i = 0; i < 32; i++) {
        float xc = x[i] - mu1;
        var1 += xc * xc;
        if (i < 31) acf1_1 += xc * (x[i + 1] - mu1);
    }
    for (int i = 32; i < 64; i++) {
        float xc = x[i] - mu2;
        var2 += xc * xc;
        if (i < 63) acf1_2 += xc * (x[i + 1] - mu2);
    }
    float freq = 0.0f;
    if (var1 > 0) acf1_1 /= var1;
    if (var2 > 0) acf1_2 /= var2;
    freq = acf1_1 - acf1_2;

    /* max deviation from mean */
    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float dev = fabsf(x[i] - mu);
        if (dev > max_dev) max_dev = dev;
    }

    /* pack features (order matches Python) */
    feat[0] = mu;
    feat[1] = std;
    feat[2] = ptp;
    feat[3] = ac[0];
    feat[4] = ac[1];
    feat[5] = ac[2];
    feat[6] = ac[3];
    feat[7] = ac[4];
    feat[8] = mean_ad1;
    feat[9] = max_ad1;
    feat[10] = mean_d1_sq;
    feat[11] = mean_ad2;
    feat[12] = zcr;
    feat[13] = level;
    feat[14] = freq;
    feat[15] = max_dev;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4143464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 16 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *x_f = malloc(sizeof(float) * 64);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* dequantize: (byte/255)*8 - 4 */
        for (int j = 0; j < 64; j++) x_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        compute_features(x_f, feat);

        /* hidden = relu(feat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```