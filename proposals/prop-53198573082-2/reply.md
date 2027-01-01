```hypothesis
Family: label-sinfeat (sinusoid feature extractor + small MLP).
Why: The task is detecting spikes, level shifts, and frequency changes in 64-sample quantized noisy sinusoids. Hand-crafted features directly target these: Goertzel DFT bins (1-8) capture frequency content; autocorrelation at lags 1,2,4,8,16 captures periodicity; max first/second differences catch spikes; half-window mean/std ratios catch level/amplitude shifts. A 16-unit ReLU MLP on 21 features combines them non-linearly with very low inference cost (~9k ops/item).
Failure: Dev accuracy < 0.97 (below featlog's 0.9795) means features or capacity insufficient.
```
```python
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 21
MAGIC = 0x53494E46  # 'SINF'
LAGS = [1, 2, 4, 8, 16]
GOERTZEL_K = list(range(1, 9))  # k=1..8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    f = (X_bytes.astype(np.float32) - 127.5) * (8.0 / 255.0)  # (n, 64)
    f_mean = f.mean(axis=1, keepdims=True)
    f_centered = f - f_mean
    var = (f_centered ** 2).sum(axis=1) + 1e-6

    # 0: mean
    feats[:, 0] = f_mean[:, 0]
    # 1: std
    feats[:, 1] = np.sqrt(var / 64.0)
    # 2: max first diff
    df = np.abs(np.diff(f, axis=1))
    feats[:, 2] = df.max(axis=1)
    # 3: max second diff
    d2f = np.abs(np.diff(f, n=2, axis=1))
    feats[:, 3] = d2f.max(axis=1)
    # 4: level shift (second half mean - first half mean)
    feats[:, 4] = f[:, 32:].mean(axis=1) - f[:, :32].mean(axis=1)
    # 5: amplitude change ratio (std second / std first)
    std1 = f[:, :32].std(axis=1)
    std2 = f[:, 32:].std(axis=1)
    feats[:, 5] = std2 / (std1 + 1e-6)

    # 6-10: autocorrelation at lags
    for idx, lag in enumerate(LAGS):
        if lag < 64:
            ac = (f_centered[:, :-lag] * f_centered[:, lag:]).sum(axis=1) / var
        else:
            ac = np.zeros(n)
        feats[:, 6 + idx] = ac

    # 11-18: Goertzel magnitudes at k=1..8
    for ki, k in enumerate(GOERTZEL_K):
        w = 2.0 * math.pi * k / 64.0
        coeff = 2.0 * math.cos(w)
        cos_w = math.cos(w)
        sin_w = math.sin(w)
        s1 = np.zeros(n, dtype=np.float32)
        s2 = np.zeros(n, dtype=np.float32)
        for t in range(64):
            s0 = f[:, t] + coeff * s1 - s2
            s2 = s1
            s1 = s0
        real = s1 - s2 * cos_w
        imag = s2 * sin_w
        feats[:, 11 + ki] = np.sqrt(real * real + imag * imag)

    # 19: spectral entropy (k=1..32)
    # Compute full rfft magnitudes for entropy
    fft = np.fft.rfft(f, axis=1)  # (n, 33)
    mag = np.abs(fft)[:, 1:]  # exclude DC, (n, 32)
    psd = mag ** 2
    psd_sum = psd.sum(axis=1, keepdims=True)
    p = psd / (psd_sum + 1e-10)
    ent = -np.sum(p * np.log(p + 1e-10), axis=1)
    feats[:, 19] = ent

    # 20: skewness, 21: excess kurtosis
    std = np.sqrt(var / 64.0)
    z = f_centered / (std[:, None] + 1e-6)
    feats[:, 20] = np.mean(z ** 3, axis=1)
    feats[:, 21] = np.mean(z ** 4, axis=1) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X_bytes.shape[1] == 64

    Z = extract_features(X_bytes)
    # Normalize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-6
    Z = (Z - feat_mean) / feat_std
    n, d = Z.shape
    assert d == N_FEAT

    rng = np.random.default_rng(SEED)
    # Init
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    out = bytearray()
    out += struct.pack("<4I", MAGIC, N_FEAT, H, C)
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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x53494E46
#define N_FEAT 21
#define N_HIDDEN 16
#define N_CLASSES 2
#define N_LAGS 5
#define LAGS {1, 2, 4, 8, 16}
#define GOERTZEL_K 8

static const int lags[N_LAGS] = LAGS;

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

static void extract_features(const unsigned char *bytes64, float *feat, const float *fmean, const float *fstd) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (bytes64[i] - 127.5f) * (8.0f / 255.0f);

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += f[i];
    float mean = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = f[i] - mean; var += d * d; }

    feat[0] = mean;
    feat[1] = sqrtf(var / 64.0f);

    float max_df = 0.0f;
    for (int i = 0; i < 63; i++) { float d = fabsf(f[i+1] - f[i]); if (d > max_df) max_df = d; }
    feat[2] = max_df;

    float max_d2f = 0.0f;
    for (int i = 0; i < 62; i++) { float d = fabsf(f[i+2] - 2*f[i+1] + f[i]); if (d > max_d2f) max_d2f = d; }
    feat[3] = max_d2f;

    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += f[i];
    for (int i = 32; i < 64; i++) sum2 += f[i];
    feat[4] = sum2/32.0f - sum1/32.0f;

    float var1 = 0.0f, var2 = 0.0f;
    float m1 = sum1/32.0f, m2 = sum2/32.0f;
    for (int i = 0; i < 32; i++) { float d = f[i] - m1; var1 += d*d; }
    for (int i = 32; i < 64; i++) { float d = f[i] - m2; var2 += d*d; }
    feat[5] = sqrtf(var2/32.0f) / (sqrtf(var1/32.0f) + 1e-6f);

    for (int li = 0; li < N_LAGS; li++) {
        int lag = lags[li];
        float ac = 0.0f;
        if (lag < 64) {
            for (int i = 0; i < 64 - lag; i++) ac += (f[i] - mean) * (f[i+lag] - mean);
            ac /= (var + 1e-6f);
        }
        feat[6 + li] = ac;
    }

    for (int ki = 0; ki < GOERTZEL_K; ki++) {
        int k = ki + 1;
        float w = 2.0f * M_PI * k / 64.0f;
        float coeff = 2.0f * cosf(w);
        float cos_w = cosf(w), sin_w = sinf(w);
        float s1 = 0.0f, s2 = 0.0f;
        for (int t = 0; t < 64; t++) {
            float s0 = f[t] + coeff * s1 - s2;
            s2 = s1; s1 = s0;
        }
        float real = s1 - s2 * cos_w;
        float imag = s2 * sin_w;
        feat[11 + ki] = sqrtf(real*real + imag*imag);
    }

    float psd[32], psd_sum = 0.0f;
    for (int ki = 0; ki < 32; ki++) {
        int k = ki + 1;
        float w = 2.0f * M_PI * k / 64.0f;
        float coeff = 2.0f * cosf(w);
        float cos_w = cosf(w), sin_w = sinf(w);
        float s1 = 0.0f, s2 = 0.0f;
        for (int t = 0; t < 64; t++) {
            float s0 = f[t] + coeff * s1 - s2;
            s2 = s1; s1 = s0;
        }
        float real = s1 - s2 * cos_w;
        float imag = s2 * sin_w;
        float mag = sqrtf(real*real + imag*imag);
        psd[ki] = mag * mag;
        psd_sum += psd[ki];
    }
    float ent = 0.0f;
    if (psd_sum > 0) {
        for (int ki = 0; ki < 32; ki++) {
            float p = psd[ki] / psd_sum;
            if (p > 0) ent -= p * logf(p);
        }
    }
    feat[19] = ent;

    float std = sqrtf(var / 64.0f) + 1e-6f;
    float skew = 0.0f, kurt = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = (f[i] - mean) / std;
        float z2 = z*z, z3 = z2*z, z4 = z3*z;
        skew += z3;
        kurt += z4;
    }
    feat[20] = skew / 64.0f;
    feat[21] = kurt / 64.0f - 3.0f;

    for (int i = 0; i < N_FEAT; i++) {
        feat[i] = (feat[i] - fmean[i]) / fstd[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != MAGIC) { fprintf(stderr, "bad magic\n"); return 3; }
    if (hdr[1] != N_FEAT || hdr[2] != N_HIDDEN || hdr[3] != N_CLASSES) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    size_t expected = 16
        + N_FEAT * 4 * 2
        + N_FEAT * N_HIDDEN * 4 + N_HIDDEN * 4
        + N_HIDDEN * N_CLASSES * 4 + N_CLASSES * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hdr + 4);
    const float *fstd = fmean + N_FEAT;
    const float *W1 = fstd + N_FEAT;
    const float *b1 = W1 + N_FEAT * N_HIDDEN;
    const float *W2 = b1 + N_HIDDEN;
    const float *b2 = W2 + N_HIDDEN * N_CLASSES;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEAT], hidden[N_HIDDEN], logits[N_CLASSES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat, fmean, fstd);

        for (int h = 0; h < N_HIDDEN; h++) {
            float sum = b1[h];
            for (int j = 0; j < N_FEAT; j++) sum += feat[j] * W1[j * N_HIDDEN + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < N_CLASSES; c++) {
            float sum = b2[c];
            for (int h = 0; h < N_HIDDEN; h++) sum += hidden[h] * W2[h * N_CLASSES + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < N_CLASSES; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```