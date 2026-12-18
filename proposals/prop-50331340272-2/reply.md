```hypothesis
Family: label-tfeat (temporal features + logistic regression). Computes 18 hand-crafted time-series features per 64-sample window (moments, differences, autocorrelations, DFT magnitudes, zero-crossings, peaks) and trains a binary logistic regression. Should beat label-linear because anomalies (spikes, level shifts, frequency changes) have distinct temporal signatures that are compressed into these features, while label-linear treats bytes independently. Failure mode: if raw bytes already suffice for linear separation, or if feature extraction noise drowns signal, accuracy matches or falls below label-linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_SAMPLES = 64
LAGS = (1, 2, 4, 8)
DFT_BINS = 4
N_FEATS = 2 + 2 + 2 + 2 + len(LAGS) + DFT_BINS + 1 + 1  # 18


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8 -> float32 features
    x = x.astype(np.float32)
    # 1-2: mean, std of x
    mean_x = x.mean()
    std_x = x.std() + 1e-8
    # 3-4: first diff mean, std
    d1 = np.diff(x)
    mean_d1 = d1.mean()
    std_d1 = d1.std() + 1e-8
    # 5-6: second diff mean, std
    d2 = np.diff(d1)
    mean_d2 = d2.mean()
    std_d2 = d2.std() + 1e-8
    # 7: max abs first diff
    max_abs_d1 = np.abs(d1).max()
    # 8: max abs second diff
    max_abs_d2 = np.abs(d2).max()
    # 9-12: autocorrelation at lags
    autocorr = []
    for lag in LAGS:
        if lag < len(x):
            x1, x2 = x[:-lag], x[lag:]
            m1, m2 = x1.mean(), x2.mean()
            s1, s2 = x1.std() + 1e-8, x2.std() + 1e-8
            corr = ((x1 - m1) * (x2 - m2)).mean() / (s1 * s2)
            autocorr.append(corr if not np.isnan(corr) else 0.0)
        else:
            autocorr.append(0.0)
    # 13-16: DFT magnitudes at bins 0..3
    dft_mags = []
    for k in range(DFT_BINS):
        real = 0.0
        imag = 0.0
        for n in range(N_SAMPLES):
            angle = -2.0 * math.pi * k * n / N_SAMPLES
            real += x[n] * math.cos(angle)
            imag += x[n] * math.sin(angle)
        dft_mags.append(math.sqrt(real * real + imag * imag))
    # 17: zero crossing rate of first diff
    zc = ((d1[:-1] * d1[1:]) < 0).sum() / max(1, len(d1) - 1)
    # 18: peak count (local maxima in x)
    peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
    feats = np.array([
        mean_x, std_x,
        mean_d1, std_d1,
        mean_d2, std_d2,
        max_abs_d1, max_abs_d2,
        *autocorr,
        *dft_mags,
        float(zc), float(peaks)
    ], dtype=np.float32)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    print("Extracting features...", file=sys.stderr)
    X_feats = np.stack([extract_features(X_raw[i]) for i in range(n)])
    n_feats = X_feats.shape[1]
    assert n_feats == N_FEATS

    feat_mean = X_feats.mean(axis=0).astype(np.float32)
    feat_std = (X_feats.std(axis=0) + 1e-8).astype(np.float32)
    X_norm = ((X_feats - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, n_feats).astype(np.float32)
    b = np.float32(0.0)

    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, int(math.ceil(SAMPLES / n)))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits = xb @ W + b
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yb
            grad_W = (xb.T @ grad) / len(yb) + L2 * W
            grad_b = grad.mean()

            t += 1
            m_W = 0.9 * m_W + 0.1 * grad_W
            v_W = 0.999 * v_W + 0.001 * grad_W * grad_W
            W -= LR * (m_W / (1 - 0.9 ** t)) / (np.sqrt(v_W / (1 - 0.999 ** t)) + 1e-8)

            m_b = 0.9 * m_b + 0.1 * grad_b
            v_b = 0.999 * v_b + 0.001 * grad_b * grad_b
            b -= LR * (m_b / (1 - 0.9 ** t)) / (np.sqrt(v_b / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x54464554  # 'TFET'
    out = struct.pack("<3i", magic, n_feats, card["classes"])
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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

#define N_SAMPLES 64
#define N_FEATS 18
#define N_LAGS 4
#define N_DFT_BINS 4

static const int LAGS[N_LAGS] = {1, 2, 4, 8};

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

static void compute_features(const unsigned char *x_bytes, float *feat,
                             const float *feat_mean, const float *feat_std) {
    float x[N_SAMPLES];
    for (int i = 0; i < N_SAMPLES; i++) x[i] = (float)x_bytes[i];

    float mean_x = 0.0f;
    for (int i = 0; i < N_SAMPLES; i++) mean_x += x[i];
    mean_x /= N_SAMPLES;

    float var_x = 0.0f;
    for (int i = 0; i < N_SAMPLES; i++) {
        float d = x[i] - mean_x;
        var_x += d * d;
    }
    float std_x = sqrtf(var_x / N_SAMPLES) + 1e-8f;

    float d1[N_SAMPLES - 1];
    for (int i = 0; i < N_SAMPLES - 1; i++) d1[i] = x[i + 1] - x[i];

    float mean_d1 = 0.0f;
    for (int i = 0; i < N_SAMPLES - 1; i++) mean_d1 += d1[i];
    mean_d1 /= (N_SAMPLES - 1);

    float var_d1 = 0.0f;
    for (int i = 0; i < N_SAMPLES - 1; i++) {
        float d = d1[i] - mean_d1;
        var_d1 += d * d;
    }
    float std_d1 = sqrtf(var_d1 / (N_SAMPLES - 1)) + 1e-8f;

    float d2[N_SAMPLES - 2];
    for (int i = 0; i < N_SAMPLES - 2; i++) d2[i] = d1[i + 1] - d1[i];

    float mean_d2 = 0.0f;
    for (int i = 0; i < N_SAMPLES - 2; i++) mean_d2 += d2[i];
    mean_d2 /= (N_SAMPLES - 2);

    float var_d2 = 0.0f;
    for (int i = 0; i < N_SAMPLES - 2; i++) {
        float d = d2[i] - mean_d2;
        var_d2 += d * d;
    }
    float std_d2 = sqrtf(var_d2 / (N_SAMPLES - 2)) + 1e-8f;

    float max_abs_d1 = 0.0f;
    for (int i = 0; i < N_SAMPLES - 1; i++) {
        float a = fabsf(d1[i]);
        if (a > max_abs_d1) max_abs_d1 = a;
    }
    float max_abs_d2 = 0.0f;
    for (int i = 0; i < N_SAMPLES - 2; i++) {
        float a = fabsf(d2[i]);
        if (a > max_abs_d2) max_abs_d2 = a;
    }

    float autocorr[N_LAGS];
    for (int li = 0; li < N_LAGS; li++) {
        int lag = LAGS[li];
        if (lag < N_SAMPLES) {
            int len = N_SAMPLES - lag;
            float sum1 = 0.0f, sum2 = 0.0f;
            for (int i = 0; i < len; i++) {
                sum1 += x[i];
                sum2 += x[i + lag];
            }
            float m1 = sum1 / len, m2 = sum2 / len;
            float var1 = 0.0f, var2 = 0.0f, cov = 0.0f;
            for (int i = 0; i < len; i++) {
                float d1 = x[i] - m1;
                float d2 = x[i + lag] - m2;
                var1 += d1 * d1;
                var2 += d2 * d2;
                cov += d1 * d2;
            }
            float s1 = sqrtf(var1 / len) + 1e-8f;
            float s2 = sqrtf(var2 / len) + 1e-8f;
            autocorr[li] = cov / (len * s1 * s2);
        } else {
            autocorr[li] = 0.0f;
        }
    }

    float dft_mags[N_DFT_BINS];
    for (int k = 0; k < N_DFT_BINS; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < N_SAMPLES; n++) {
            float angle = -2.0f * M_PI * k * n / N_SAMPLES;
            real += x[n] * cosf(angle);
            imag += x[n] * sinf(angle);
        }
        dft_mags[k] = sqrtf(real * real + imag * imag);
    }

    int zc = 0;
    for (int i = 0; i < N_SAMPLES - 2; i++) {
        if (d1[i] * d1[i + 1] < 0.0f) zc++;
    }
    float zc_rate = (float)zc / (N_SAMPLES - 2 > 0 ? N_SAMPLES - 2 : 1);

    int peaks = 0;
    for (int i = 1; i < N_SAMPLES - 1; i++) {
        if (x[i] > x[i - 1] && x[i] > x[i + 1]) peaks++;
    }

    float raw_feats[N_FEATS] = {
        mean_x, std_x,
        mean_d1, std_d1,
        mean_d2, std_d2,
        max_abs_d1, max_abs_d2,
        autocorr[0], autocorr[1], autocorr[2], autocorr[3],
        dft_mags[0], dft_mags[1], dft_mags[2], dft_mags[3],
        zc_rate, (float)peaks
    };

    for (int i = 0; i < N_FEATS; i++) {
        feat[i] = (raw_feats[i] - feat_mean[i]) / feat_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x54464554) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feats = hd[1], C = hd[2];
    if (n_feats != N_FEATS || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)n_feats * 4 * 3 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + n_feats;
    const float *W = feat_std + n_feats;
    const float *b = (const float *)(W + n_feats);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEATS];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N_SAMPLES) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N_SAMPLES); return 3; }
        compute_features(xi, feat, feat_mean, feat_std);

        float logit = b[0];
        for (int j = 0; j < n_feats; j++) logit += feat[j] * W[j];
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```