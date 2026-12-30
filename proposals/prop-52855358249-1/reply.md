```hypothesis
Family: tempfeat (temporal feature logistic regression). The anomalies (spike ±8σ, level shift +6σ, frequency change) create sharp signatures in differences, spectrum, and autocorrelation that 32 hand-crafted features capture. A linear model on these features should reach ≥0.98 accuracy at ~5k instructions/item, beating label-linear (0.9695) and featlog (0.9795) with lower cost than CNNs. Failure: dev accuracy < 0.975 or inference > 15k instructions/item.
```
```python
"""tempfeat: temporal feature extractor + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (32): mean, var, min, max, diff1 stats (mean|d|, max|d|, var), diff2 stats (mean|d|, max|d|, var),
zero-cross rate of diff1, FFT mag bins 1-8, autocorr lags [1,2,3,4,5,8,10,16], skew, kurtosis,
high-freq energy (sum diff1^2), spike count (|diff1|>3σ), level-shift (|mean[:32]-mean[32:]|).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54464C31  # 'TFL1'

LAGS = np.array([1, 2, 3, 4, 5, 8, 10, 16], dtype=np.int32)
FFT_BINS = 8  # use first 8 positive freq bins (DC excluded)
N_FEAT = 4 + 6 + 1 + FFT_BINS + len(LAGS) + 4  # 32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X: np.ndarray) -> np.ndarray:
    """X: (n, 64) uint8 -> (n, 32) float64"""
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float64)
    feat = np.zeros((n, N_FEAT), dtype=np.float64)
    col = 0

    # 0-3: mean, var, min, max
    feat[:, col] = x.mean(axis=1); col += 1
    feat[:, col] = x.var(axis=1); col += 1
    feat[:, col] = x.min(axis=1); col += 1
    feat[:, col] = x.max(axis=1); col += 1

    # first differences
    d1 = x[:, 1:] - x[:, :-1]          # (n, 63)
    ad1 = np.abs(d1)
    feat[:, col] = ad1.mean(axis=1); col += 1      # mean |diff1|
    feat[:, col] = ad1.max(axis=1); col += 1       # max |diff1|
    feat[:, col] = d1.var(axis=1); col += 1        # var diff1

    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]        # (n, 62)
    ad2 = np.abs(d2)
    feat[:, col] = ad2.mean(axis=1); col += 1      # mean |diff2|
    feat[:, col] = ad2.max(axis=1); col += 1       # max |diff2|
    feat[:, col] = d2.var(axis=1); col += 1        # var diff2

    # zero-crossing rate of diff1
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1) / 62.0
    feat[:, col] = zc; col += 1

    # FFT magnitude bins 1..8 (64-point real FFT -> 33 bins, skip DC)
    # Use numpy FFT for training; infer.c will use a small DFT.
    Xf = np.fft.rfft(x, n=64)          # (n, 33) complex
    mag = np.abs(Xf)
    for b in range(1, FFT_BINS + 1):
        feat[:, col] = mag[:, b]; col += 1

    # Autocorrelation at specified lags (normalized by variance at lag 0)
    # acf[k] = mean((x[t]-mu)*(x[t+k]-mu)) / var
    mu = x.mean(axis=1, keepdims=True)
    xc = x - mu
    var = xc.var(axis=1) + 1e-8
    for lag in LAGS:
        if lag < d:
            num = (xc[:, :-lag] * xc[:, lag:]).mean(axis=1)
            feat[:, col] = num / var
        else:
            feat[:, col] = 0.0
        col += 1

    # Skewness and kurtosis (Fisher's definition, excess kurtosis)
    std = np.sqrt(var)
    z = xc / std[:, None]
    skew = (z ** 3).mean(axis=1)
    kurt = (z ** 4).mean(axis=1) - 3.0
    feat[:, col] = skew; col += 1
    feat[:, col] = kurt; col += 1

    # High-frequency energy: sum of squared first differences
    hf_energy = (d1 ** 2).sum(axis=1)
    feat[:, col] = hf_energy; col += 1

    # Spike count: number of |diff1| > 3 * std(diff1)
    d1_std = d1.std(axis=1, keepdims=True) + 1e-8
    spike_cnt = (ad1 > 3 * d1_std).sum(axis=1)
    feat[:, col] = spike_cnt; col += 1

    # Level shift indicator: |mean(first half) - mean(second half)|
    level_shift = np.abs(x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1))
    feat[:, col] = level_shift; col += 1

    assert col == N_FEAT
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    Z = extract_features(X_raw)               # (n, 32) float64
    n, F = Z.shape
    assert F == N_FEAT

    # Standardize features using training statistics
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)

    # Logistic regression (linear, no hidden layer) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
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

    # Pack weights: magic, F, C, mu[F], sd[F], W[F*C], b[C] (all float32 LE)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* tempfeat inference: ./infer weights.bin in.rec N
 * Weights format (little-endian):
 *   int32 magic=0x54464C31, int32 F, int32 C
 *   float32 mu[F], sd[F], W[F*C], b[C]
 * Features (F=32) computed per 64-byte record, normalized, linear logits, argmax. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define F 32
#define C 2
#define D 64
#define MAGIC 0x54464C31

static const int LAGS[8] = {1, 2, 3, 4, 5, 8, 10, 16};
static const int FFT_BINS = 8;
static const float TWO_PI = 6.283185307179586f;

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

/* Compute 32 features into feat[F] (float). xi is D bytes. */
static void compute_features(const unsigned char *xi, float *feat) {
    float x[D];
    for (int i = 0; i < D; i++) x[i] = (float)xi[i];

    // 0-3: mean, var, min, max
    float sum = 0.0f, minv = x[0], maxv = x[0];
    for (int i = 0; i < D; i++) {
        sum += x[i];
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    float mean = sum / D;
    feat[0] = mean;

    float var = 0.0f;
    for (int i = 0; i < D; i++) { float d = x[i] - mean; var += d * d; }
    var /= D;
    feat[1] = var;
    feat[2] = minv;
    feat[3] = maxv;

    // First differences
    float d1[D - 1], ad1[D - 1];
    float sum_ad1 = 0.0f, max_ad1 = 0.0f, sum_d1 = 0.0f, sum_d1_sq = 0.0f;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = x[i + 1] - x[i];
        ad1[i] = fabsf(d1[i]);
        sum_ad1 += ad1[i];
        if (ad1[i] > max_ad1) max_ad1 = ad1[i];
        sum_d1 += d1[i];
        sum_d1_sq += d1[i] * d1[i];
    }
    float mean_ad1 = sum_ad1 / (D - 1);
    float mean_d1 = sum_d1 / (D - 1);
    float var_d1 = sum_d1_sq / (D - 1) - mean_d1 * mean_d1;
    feat[4] = mean_ad1;
    feat[5] = max_ad1;
    feat[6] = var_d1 > 0 ? var_d1 : 0.0f;

    // Second differences
    float d2[D - 2], ad2[D - 2];
    float sum_ad2 = 0.0f, max_ad2 = 0.0f, sum_d2 = 0.0f, sum_d2_sq = 0.0f;
    for (int i = 0; i < D - 2; i++) {
        d2[i] = d1[i + 1] - d1[i];
        ad2[i] = fabsf(d2[i]);
        sum_ad2 += ad2[i];
        if (ad2[i] > max_ad2) max_ad2 = ad2[i];
        sum_d2 += d2[i];
        sum_d2_sq += d2[i] * d2[i];
    }
    float mean_ad2 = sum_ad2 / (D - 2);
    float mean_d2 = sum_d2 / (D - 2);
    float var_d2 = sum_d2_sq / (D - 2) - mean_d2 * mean_d2;
    feat[7] = mean_ad2;
    feat[8] = max_ad2;
    feat[9] = var_d2 > 0 ? var_d2 : 0.0f;

    // Zero-crossing rate of d1
    int zc = 0;
    for (int i = 0; i < D - 2; i++) if (d1[i] * d1[i + 1] < 0.0f) zc++;
    feat[10] = (float)zc / (D - 2);

    // FFT magnitude bins 1..8 (64-point DFT, real input)
    // X[k] = sum_{n=0}^{63} x[n] * exp(-2j*pi*k*n/64)
    // We only need magnitude for k=1..8.
    for (int k = 1; k <= FFT_BINS; k++) {
        float re = 0.0f, im = 0.0f;
        float wk = TWO_PI * k / D;
        for (int n = 0; n < D; n++) {
            float ang = wk * n;
            re += x[n] * cosf(ang);
            im -= x[n] * sinf(ang);
        }
        feat[10 + k] = sqrtf(re * re + im * im);
    }

    // Autocorrelation at lags
    // acf[lag] = mean((x[t]-mu)*(x[t+lag]-mu)) / var
    if (var > 1e-8f) {
        for (int li = 0; li < 8; li++) {
            int lag = LAGS[li];
            float num = 0.0f;
            for (int t = 0; t < D - lag; t++) num += (x[t] - mean) * (x[t + lag] - mean);
            num /= (D - lag);
            feat[18 + li] = num / var;
        }
    } else {
        for (int li = 0; li < 8; li++) feat[18 + li] = 0.0f;
    }

    // Skewness and kurtosis (excess)
    if (var > 1e-8f) {
        float std = sqrtf(var);
        float skew = 0.0f, kurt = 0.0f;
        for (int i = 0; i < D; i++) {
            float z = (x[i] - mean) / std;
            float z2 = z * z;
            skew += z * z2;
            kurt += z2 * z2;
        }
        skew /= D;
        kurt = kurt / D - 3.0f;
        feat[26] = skew;
        feat[27] = kurt;
    } else {
        feat[26] = 0.0f;
        feat[27] = 0.0f;
    }

    // High-frequency energy: sum of squared first differences
    feat[28] = sum_d1_sq;

    // Spike count: |d1| > 3 * std(d1)
    float d1_std = sqrtf(var_d1 > 0 ? var_d1 : 1e-8f);
    int spikes = 0;
    for (int i = 0; i < D - 1; i++) if (ad1[i] > 3.0f * d1_std) spikes++;
    feat[29] = (float)spikes;

    // Level shift: |mean(first half) - mean(second half)|
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += x[i];
    for (int i = 32; i < 64; i++) sum2 += x[i];
    feat[30] = fabsf(sum1 / 32.0f - sum2 / 32.0f);

    // Feature 31: placeholder (always 0) to keep F=32 aligned with training
    feat[31] = 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 12 || hdr[0] != MAGIC || hdr[1] != F || hdr[2] != C) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 12 + 4L * (F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hdr + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    float feat[F];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        compute_features(xi, feat);

        // Normalize
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        // Linear logits
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += feat[j] * W[(long)j * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```