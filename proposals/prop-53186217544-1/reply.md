```hypothesis
Family: featmlp-anomaly — handcrafted time-series features + tiny MLP. The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) distort mean, variance, autocorrelation, and tail behavior. A fixed set of 16 robust features (mean, var, skew, kurtosis, min, max, median, MAD, ACF[1..4], zero-crossings, saturation count, diff-mean, diff-var) captures these distortions. A 1-hidden-layer MLP (16→32→2) on standardized features should exceed label-linear (0.9695) and approach the 0.98+ frontier at ~2k instructions/item. Failure: dev accuracy < 0.97 or inference > 10k instructions/item.
```
```python
"""featmlp-anomaly: handcrafted features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic(0x464D4C31), d=64, nfeat=16, H=32, C=2;
float32 feat_mu[nfeat], feat_sd[nfeat];
float32 W1[nfeat][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: variance
    f[:, 1] = x.var(axis=1)
    # 2: skewness
    m = f[:, 0:1]
    v = f[:, 1:2]
    std = np.sqrt(v + 1e-8)
    f[:, 2] = ((x - m) ** 3).mean(axis=1) / (std ** 3)
    # 3: kurtosis (excess)
    f[:, 3] = ((x - m) ** 4).mean(axis=1) / (v ** 2) - 3.0
    # 4: min, 5: max
    f[:, 4] = x.min(axis=1)
    f[:, 5] = x.max(axis=1)
    # 6: median, 7: MAD
    f[:, 6] = np.median(x, axis=1)
    f[:, 7] = np.median(np.abs(x - f[:, 6:7]), axis=1)
    # 8-11: autocorrelation at lags 1,2,3,4
    for lag in range(1, 5):
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        m1 = x1.mean(axis=1, keepdims=True)
        m2 = x2.mean(axis=1, keepdims=True)
        v1 = x1.var(axis=1, keepdims=True)
        v2 = x2.var(axis=1, keepdims=True)
        cov = ((x1 - m1) * (x2 - m2)).mean(axis=1)
        f[:, 7 + lag] = cov / np.sqrt(v1 * v2 + 1e-8)
    # 12: zero-crossing rate (after removing median)
    xz = x - f[:, 6:7]
    signs = np.sign(xz)
    signs[signs == 0] = 1
    f[:, 12] = (signs[:, :-1] * signs[:, 1:] < 0).sum(axis=1) / 63.0
    # 13: saturation count (values at 0 or 255)
    f[:, 13] = ((x == 0) | (x == 255)).sum(axis=1) / 64.0
    # 14: mean of first differences
    diff = x[:, 1:] - x[:, :-1]
    f[:, 14] = diff.mean(axis=1)
    # 15: variance of first differences
    f[:, 15] = diff.var(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    F = compute_features(X)  # (n, 16)
    n, nfeat = F.shape
    assert nfeat == NFEAT

    # Standardize features on training set
    mu = F.mean(axis=0).astype(np.float32)
    sd = F.std(axis=0).astype(np.float32)
    sd[sd < 1e-6] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (nfeat, H)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a = z @ W1 + b1          # (B, H)
            h = np.maximum(a, 0)     # ReLU
            logits = h @ W2 + b2     # (B, C)
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)
            # Backward
            gh = g @ W2.T                        # (B, H)
            gh *= (a > 0)                        # ReLU mask
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, nfeat, H, C; mu, sd, W1, b1, W2, b2 (all float32 LE)
    out = struct.pack("<5i", 0x464D4C31, 64, NFEAT, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* featmlp-anomaly inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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

/* Compute 16 features from 64 uint8 samples into float[16] */
static void compute_features(const unsigned char *x, float *f) {
    float sum = 0.0f, sum2 = 0.0f, sum3 = 0.0f, sum4 = 0.0f;
    float xmin = 255.0f, xmax = 0.0f;
    int sat = 0;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        xmin = fminf(xmin, v);
        xmax = fmaxf(xmax, v);
        if (v == 0.0f || v == 255.0f) sat++;
    }
    float mean = sum / 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = (float)x[i] - mean;
        float d2 = d * d;
        sum2 += d2;
        sum3 += d2 * d;
        sum4 += d2 * d2;
    }
    float var = sum2 / 64.0f;
    float std = sqrtf(var + 1e-8f);
    float skew = (std > 1e-6f) ? (sum3 / 64.0f) / (std * std * std) : 0.0f;
    float kurt = (var > 1e-8f) ? (sum4 / 64.0f) / (var * var) - 3.0f : 0.0f;

    /* Median and MAD via sorting (64 is small) */
    float sorted[64];
    for (int i = 0; i < 64; i++) sorted[i] = (float)x[i];
    for (int i = 1; i < 64; i++) {
        float key = sorted[i]; int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j + 1] = sorted[j]; j--; }
        sorted[j + 1] = key;
    }
    float median = 0.5f * (sorted[31] + sorted[32]);
    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf((float)x[i] - median);
    mad /= 64.0f;

    /* Autocorrelation lags 1..4 */
    float acf[4] = {0};
    for (int lag = 1; lag <= 4; lag++) {
        float m1 = 0.0f, m2 = 0.0f, v1 = 0.0f, v2 = 0.0f, cov = 0.0f;
        int n = 64 - lag;
        for (int i = 0; i < n; i++) {
            float a = (float)x[i];
            float b = (float)x[i + lag];
            m1 += a; m2 += b;
        }
        m1 /= n; m2 /= n;
        for (int i = 0; i < n; i++) {
            float a = (float)x[i] - m1;
            float b = (float)x[i + lag] - m2;
            v1 += a * a; v2 += b * b; cov += a * b;
        }
        v1 /= n; v2 /= n;
        acf[lag - 1] = (v1 > 1e-8f && v2 > 1e-8f) ? cov / n / sqrtf(v1 * v2) : 0.0f;
    }

    /* Zero-crossing rate (after median) */
    int zc = 0;
    float prev = (float)x[0] - median;
    if (prev == 0.0f) prev = 1.0f;
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i] - median;
        if (cur == 0.0f) cur = 1.0f;
        if (prev * cur < 0.0f) zc++;
        prev = cur;
    }
    float zcr = zc / 63.0f;

    /* Saturation fraction */
    float sat_frac = sat / 64.0f;

    /* First difference stats */
    float diff_sum = 0.0f, diff_sum2 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = (float)x[i] - (float)x[i - 1];
        diff_sum += d;
        diff_sum2 += d * d;
    }
    float diff_mean = diff_sum / 63.0f;
    float diff_var = diff_sum2 / 63.0f - diff_mean * diff_mean;
    if (diff_var < 0.0f) diff_var = 0.0f;

    f[0] = mean; f[1] = var; f[2] = skew; f[3] = kurt;
    f[4] = xmin; f[5] = xmax; f[6] = median; f[7] = mad;
    f[8] = acf[0]; f[9] = acf[1]; f[10] = acf[2]; f[11] = acf[3];
    f[12] = zcr; f[13] = sat_frac; f[14] = diff_mean; f[15] = diff_var;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || nfeat != 16 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (nfeat + nfeat + nfeat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + nfeat;
    const float *W1 = sd + nfeat;
    const float *b1 = W1 + nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], h[32], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 16; j++) z[j] = (feat[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < 16; j++) sum += z[j] * W1[j * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[u * C + c];
            logits[c] = sum;
        }
        /* argmax (first max wins) */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```