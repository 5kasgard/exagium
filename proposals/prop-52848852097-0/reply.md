```hypothesis
Family: label-temporal (handcrafted temporal features + logistic regression).
Why: Anomalies are temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids. Label-linear treats each position independently, missing temporal structure. Twenty engineered features (differences, rolling stats, autocorrelations, outlier fractions, spectral proxies) capture these patterns; a linear model on them should be more accurate and faster (20 features vs 64×256 lookup tables).
Failure signal: Dev accuracy ≤ label-linear baseline, or inference cost per item not lower.
```
```python
"""label-temporal: handcrafted temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54454D50, version, nfeat=20, nclass=2, feat_mean[20], feat_std[20], W[20][2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # 'TEMP'
NFEAT = 20
NCLASS = 2
SCALE = 8.0 / 255.0
CENTER = 127.5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):  # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, NFEAT), dtype=np.float32)
    # normalize to approx [-4, 4]
    X = (X_bytes.astype(np.float32) - CENTER) * SCALE
    for i in range(n):
        x = X[i]
        f = feats[i]
        # 0: mean
        mu = x.mean()
        f[0] = mu
        # 1: std
        sd = x.std()
        f[1] = sd if sd > 1e-6 else 1e-6
        # diff1
        d1 = x[1:] - x[:-1]
        ad1 = np.abs(d1)
        # 2: mean |diff1|
        f[2] = ad1.mean()
        # 3: std diff1
        f[3] = d1.std()
        # 4: max |diff1|
        f[4] = ad1.max()
        # diff2
        d2 = d1[1:] - d1[:-1]
        # 5: mean |diff2|
        f[5] = np.abs(d2).mean()
        # 6: zero crossings of diff1
        f[6] = np.sum(d1[:-1] * d1[1:] < 0)
        # 7,8,9: autocorr lag 1,2,3
        xc = x - mu
        var = np.sum(xc * xc)
        if var > 1e-12:
            for lag, idx in [(1,7), (2,8), (3,9)]:
                f[idx] = np.sum(xc[:-lag] * xc[lag:]) / var
        else:
            f[7] = f[8] = f[9] = 0.0
        # 10: kurtosis (excess)
        if sd > 1e-6:
            z = (x - mu) / sd
            f[10] = np.mean(z**4) - 3.0
            # 11: skewness
            f[11] = np.mean(z**3)
        else:
            f[10] = f[11] = 0.0
        # 12: fraction |x-mu| > 2*sd
        f[12] = np.mean(np.abs(x - mu) > 2 * sd)
        # 13,14: max/min rolling mean over window 8
        if n > 0:  # always true
            rm = np.convolve(x, np.ones(8)/8, mode='valid')
            f[13] = rm.max()
            f[14] = rm.min()
            # 15: max rolling std over window 8
            # rolling variance: E[x^2] - E[x]^2
            rs = np.convolve(x*x, np.ones(8)/8, mode='valid') - rm*rm
            rs = np.maximum(rs, 0)
            f[15] = np.sqrt(rs).max()
        else:
            f[13] = f[14] = f[15] = 0.0
        # 16: energy ratio first half / total
        e1 = np.sum(x[:32]**2)
        e2 = np.sum(x[32:]**2)
        f[16] = e1 / (e1 + e2 + 1e-12)
        # 17: zero crossings of signal
        f[17] = np.sum(x[:-1] * x[1:] < 0)
        # 18: number of local maxima
        f[18] = np.sum((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]))
        # 19: max absolute value
        f[19] = np.max(np.abs(x))
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    # Extract features
    Z = extract_features(X_bytes)
    n, d = Z.shape
    assert d == NFEAT

    # Standardize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd = np.maximum(sd, 1e-6)
    Z = (Z - mu) / sd

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, NCLASS)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(NCLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, 1, NFEAT, NCLASS)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1).
 * Weights format: magic(0x54454D50), version, nfeat=20, nclass=2,
 *   feat_mean[20] float32, feat_std[20] float32, W[20][2] float32, b[2] float32. */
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

#define NFEAT 20
#define NCLASS 2
#define SCALE (8.0f / 255.0f)
#define CENTER 127.5f

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54454D50 || hd[1] != 1 || hd[2] != NFEAT || hd[3] != NCLASS) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    size_t expected = 16 + (size_t)NFEAT * 4 * 2 + (size_t)NFEAT * NCLASS * 4 + (size_t)NCLASS * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + NFEAT;
    const float *W         = feat_std + NFEAT;
    const float *b         = W + NFEAT * NCLASS;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[NFEAT], logits[NCLASS];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float [-4,4]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] - CENTER) * SCALE;

        // Feature extraction (match Python exactly)
        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += xf[j];
        mu /= 64.0f;
        feat[0] = mu;

        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mu; var += d * d; }
        float sd = sqrtf(var / 64.0f);
        if (sd < 1e-6f) sd = 1e-6f;
        feat[1] = sd;

        float d1[63], ad1[63];
        for (int j = 0; j < 63; j++) { d1[j] = xf[j+1] - xf[j]; ad1[j] = fabsf(d1[j]); }
        float mean_ad1 = 0.0f, max_ad1 = 0.0f;
        for (int j = 0; j < 63; j++) { mean_ad1 += ad1[j]; if (ad1[j] > max_ad1) max_ad1 = ad1[j]; }
        feat[2] = mean_ad1 / 63.0f;
        feat[4] = max_ad1;

        float var_d1 = 0.0f, mean_d1 = 0.0f;
        for (int j = 0; j < 63; j++) mean_d1 += d1[j];
        mean_d1 /= 63.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var_d1 += d * d; }
        feat[3] = sqrtf(var_d1 / 63.0f);

        float d2[62], mean_ad2 = 0.0f;
        for (int j = 0; j < 62; j++) { d2[j] = d1[j+1] - d1[j]; mean_ad2 += fabsf(d2[j]); }
        feat[5] = mean_ad2 / 62.0f;

        int zc_d1 = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc_d1++;
        feat[6] = (float)zc_d1;

        // Autocorr lag 1,2,3
        if (var > 1e-12f) {
            for (int lag = 1; lag <= 3; lag++) {
                float num = 0.0f;
                for (int j = 0; j < 64 - lag; j++) num += (xf[j] - mu) * (xf[j+lag] - mu);
                feat[6 + lag] = num / var;
            }
        } else {
            feat[7] = feat[8] = feat[9] = 0.0f;
        }

        // Kurtosis, skewness
        if (sd > 1e-6f) {
            float m3 = 0.0f, m4 = 0.0f;
            for (int j = 0; j < 64; j++) {
                float z = (xf[j] - mu) / sd;
                float z2 = z * z; m3 += z * z2; m4 += z2 * z2;
            }
            feat[10] = m4 / 64.0f - 3.0f;
            feat[11] = m3 / 64.0f;
        } else {
            feat[10] = feat[11] = 0.0f;
        }

        // Fraction outliers > 2sd
        int outliers = 0;
        for (int j = 0; j < 64; j++) if (fabsf(xf[j] - mu) > 2.0f * sd) outliers++;
        feat[12] = outliers / 64.0f;

        // Rolling mean/std window 8
        float rm[57], max_rm = -1e30f, min_rm = 1e30f;
        for (int j = 0; j < 57; j++) {
            float sum = 0.0f;
            for (int k = 0; k < 8; k++) sum += xf[j+k];
            rm[j] = sum / 8.0f;
            if (rm[j] > max_rm) max_rm = rm[j];
            if (rm[j] < min_rm) min_rm = rm[j];
        }
        feat[13] = max_rm; feat[14] = min_rm;

        float max_rsd = 0.0f;
        for (int j = 0; j < 57; j++) {
            float sum2 = 0.0f;
            for (int k = 0; k < 8; k++) sum2 += xf[j+k] * xf[j+k];
            float rv = sum2 / 8.0f - rm[j] * rm[j];
            if (rv < 0) rv = 0;
            float rsd = sqrtf(rv);
            if (rsd > max_rsd) max_rsd = rsd;
        }
        feat[15] = max_rsd;

        // Energy ratio first half
        float e1 = 0.0f, e2 = 0.0f;
        for (int j = 0; j < 32; j++) e1 += xf[j] * xf[j];
        for (int j = 32; j < 64; j++) e2 += xf[j] * xf[j];
        feat[16] = e1 / (e1 + e2 + 1e-12f);

        // Zero crossings signal
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xf[j] * xf[j+1] < 0.0f) zc++;
        feat[17] = (float)zc;

        // Local maxima
        int lmax = 0;
        for (int j = 1; j < 63; j++) if (xf[j] > xf[j-1] && xf[j] > xf[j+1]) lmax++;
        feat[18] = (float)lmax;

        // Max absolute value
        float max_abs = 0.0f;
        for (int j = 0; j < 64; j++) { float a = fabsf(xf[j]); if (a > max_abs) max_abs = a; }
        feat[19] = max_abs;

        // Standardize
        for (int j = 0; j < NFEAT; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // Logits
        for (int c = 0; c < NCLASS; c++) {
            float sum = b[c];
            for (int j = 0; j < NFEAT; j++) sum += feat[j] * W[j * NCLASS + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```