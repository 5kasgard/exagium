```hypothesis
Family: anomlp (anomaly MLP with engineered spectral/temporal features).
Why: The task is detecting injected anomalies (spikes, level shifts, frequency changes) in 64-sample noisy sinusoids. Hand-crafted features (DFT magnitudes at key bins, autocorrelation, zero-crossings, spike fractions, spectral shape) directly target these anomaly types and are cheap to compute in C. A small MLP (32→16→2) on top captures non-linear interactions. This should beat label-linear (logistic regression on raw bytes) by using domain-appropriate features, while staying far cheaper than generic CNNs/MLPs on raw bytes.
Failure signal: Dev accuracy ≤ label-linear (≈0.94–0.95) or instructions/item > 50k (feat-mlp is 493k).
```

```python
"""anomlp: anomaly detection via engineered features + small MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (32): mean, std, range, max|diff|, mean|diff|, DFT mags bins 1-16,
spectral energy, centroid, flatness, zero-cross rate, ACF lag1, max ACF lag2-32,
kurtosis, skew, frac>mean+2std, frac<mean-2std, linear slope.
MLP: 32->16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600k/n)).
Weights: magic(ANOM), n_feat=32, H=16, C=2, feat_mean[32], feat_std[32], W1[32,16], b1[16], W2[16,2], b2[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

H, C = 16, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEA = 32
MAGIC = 0x4D4F4E41  # 'ANOM' little-endian
DFT_BINS = np.arange(1, 17, dtype=np.int32)  # 1..16
N = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 32) float32 features."""
    n = X_bytes.shape[0]
    x = X_bytes.astype(np.float32) - 128.0  # centered, proportional to dequantized
    feats = np.zeros((n, N_FEA), dtype=np.float32)

    # 0: mean, 1: std, 2: range, 3: max|diff|, 4: mean|diff|
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.max(axis=1) - x.min(axis=1)
    diff = np.diff(x, axis=1)
    adiff = np.abs(diff)
    feats[:, 3] = adiff.max(axis=1)
    feats[:, 4] = adiff.mean(axis=1)

    # 5-20: DFT magnitudes bins 1..16
    angles = 2 * np.pi * np.outer(DFT_BINS, np.arange(N)) / N  # (16, 64)
    cosA = np.cos(angles).astype(np.float32)
    sinA = np.sin(angles).astype(np.float32)
    re = x @ cosA.T
    im = x @ (-sinA).T
    mags = np.sqrt(re*re + im*im)
    feats[:, 5:21] = mags

    # 21: spectral energy (sum mags 1..16)
    feats[:, 21] = mags.sum(axis=1)
    # 22: spectral centroid
    bin_idx = (DFT_BINS + 1).astype(np.float32)  # 1..16
    feats[:, 22] = (mags * bin_idx).sum(axis=1) / (mags.sum(axis=1) + 1e-8)
    # 23: spectral flatness (geometric / arithmetic mean)
    geom = np.exp(np.log(mags + 1e-8).mean(axis=1))
    arith = mags.mean(axis=1)
    feats[:, 23] = geom / (arith + 1e-8)

    # 24: zero-crossing rate (sign changes in centered)
    signs = np.sign(x)
    zc = (signs[:, 1:] * signs[:, :-1] < 0).sum(axis=1)
    feats[:, 24] = zc.astype(np.float32) / (N - 1)

    # 25: ACF lag 1, 26: max ACF lag 2..32
    xc = x - x.mean(axis=1, keepdims=True)
    var = (xc**2).mean(axis=1) + 1e-8
    acf1 = (xc[:, :-1] * xc[:, 1:]).mean(axis=1) / var
    feats[:, 25] = acf1
    max_acf = np.zeros(n, dtype=np.float32)
    for lag in range(2, 33):
        acf = (xc[:, :-lag] * xc[:, lag:]).mean(axis=1) / var
        max_acf = np.maximum(max_acf, acf)
    feats[:, 26] = max_acf

    # 27: kurtosis (excess), 28: skewness
    xc3 = xc**3
    xc4 = xc**4
    std3 = var * np.sqrt(var)
    std4 = var**2
    feats[:, 28] = (xc3.mean(axis=1) / std3)  # skew
    feats[:, 27] = (xc4.mean(axis=1) / std4) - 3.0  # excess kurtosis

    # 29: frac > mean+2std, 30: frac < mean-2std
    hi = feats[:, 0] + 2 * feats[:, 1]
    lo = feats[:, 0] - 2 * feats[:, 1]
    feats[:, 29] = (x > hi[:, None]).mean(axis=1)
    feats[:, 30] = (x < lo[:, None]).mean(axis=1)

    # 31: linear slope (n=0..63, mean_n=31.5, denom=21840)
    n_idx = np.arange(N, dtype=np.float32) - 31.5
    denom = 21840.0
    slope = (xc * n_idx).sum(axis=1) / denom
    feats[:, 31] = slope

    return feats

def softmax_grad(logits, y):
    """logits (B,C), y (B,) -> grad (B,C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["classes"] == 2 and card["input"]["bytes"] == 64

    # Features
    Z = compute_features(X_bytes)
    n, d = Z.shape
    assert d == N_FEA

    # Normalize features (fit on all train)
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z_norm = ((Z - f_mean) / f_std).astype(np.float32)

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_norm[idx], y[idx]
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
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, n_feat, H, C, f_mean[32], f_std[32], W1[32*16], b1[16], W2[16*2], b2[2]
    out = struct.pack("<4i", MAGIC, N_FEA, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anomlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(ANOM), n_feat=32, H=16, C=2,
 *   feat_mean[32], feat_std[32], W1[32*16], b1[16], W2[16*2], b2[2] (float32 LE). */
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

/* Precomputed DFT tables for bins 1..16, n=0..63: cos(2πkn/64), -sin(2πkn/64) */
static void build_dft_tables(float cos_tab[16][64], float nsin_tab[16][64]) {
    for (int k = 0; k < 16; k++) {
        int bin = k + 1;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * 3.14159265358979323846f * bin * n / 64.0f;
            cos_tab[k][n] = cosf(angle);
            nsin_tab[k][n] = -sinf(angle);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;

    /* Load and validate weights */
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 32 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (32*2 + 32*16 + 16 + 16*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += 32;
    const float *feat_std  = p; p += 32;
    const float *W1 = p; p += 32*16;
    const float *b1 = p; p += 16;
    const float *W2 = p; p += 16*2;
    const float *b2 = p;

    /* Input records */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* DFT tables */
    float cos_tab[16][64], nsin_tab[16][64];
    build_dft_tables(cos_tab, nsin_tab);

    /* Workspace */
    float feats[32];
    float hidden[16];
    float logits[2];
    float xc[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Center bytes: xc[n] = xi[n] - 128.0f */
        float sum = 0.0f, sum2 = 0.0f;
        for (int n = 0; n < 64; n++) {
            float v = (float)xi[n] - 128.0f;
            xc[n] = v;
            sum += v;
            sum2 += v*v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean*mean;
        float std = sqrtf(var > 0 ? var : 1e-8f);

        /* Features 0-4: mean, std, range, max|diff|, mean|diff| */
        float mn = xc[0], mx = xc[0], max_adiff = 0.0f, sum_adiff = 0.0f;
        for (int n = 0; n < 64; n++) {
            if (xc[n] < mn) mn = xc[n];
            if (xc[n] > mx) mx = xc[n];
        }
        for (int n = 1; n < 64; n++) {
            float d = fabsf(xc[n] - xc[n-1]);
            if (d > max_adiff) max_adiff = d;
            sum_adiff += d;
        }
        feats[0] = mean;
        feats[1] = std;
        feats[2] = mx - mn;
        feats[3] = max_adiff;
        feats[4] = sum_adiff / 63.0f;

        /* Features 5-20: DFT magnitudes bins 1..16 */
        float mags[16];
        for (int kk = 0; kk < 16; kk++) {
            float re = 0.0f, im = 0.0f;
            const float *ct = cos_tab[kk];
            const float *st = nsin_tab[kk];
            for (int n = 0; n < 64; n++) {
                float xn = xc[n];
                re += xn * ct[n];
                im += xn * st[n];
            }
            mags[kk] = sqrtf(re*re + im*im);
            feats[5 + kk] = mags[kk];
        }

        /* Feature 21: spectral energy */
        float energy = 0.0f;
        for (int kk = 0; kk < 16; kk++) energy += mags[kk];
        feats[21] = energy;

        /* Feature 22: spectral centroid */
        float centroid_num = 0.0f;
        for (int kk = 0; kk < 16; kk++) centroid_num += mags[kk] * (kk + 1.0f);
        feats[22] = centroid_num / (energy + 1e-8f);

        /* Feature 23: spectral flatness */
        float log_sum = 0.0f;
        for (int kk = 0; kk < 16; kk++) log_sum += logf(mags[kk] + 1e-8f);
        float geom = expf(log_sum / 16.0f);
        float arith = energy / 16.0f;
        feats[23] = geom / (arith + 1e-8f);

        /* Feature 24: zero-crossing rate */
        int zc = 0;
        for (int n = 1; n < 64; n++) if ((xc[n] > 0) != (xc[n-1] > 0)) zc++;
        feats[24] = (float)zc / 63.0f;

        /* Features 25-26: ACF lag1, max ACF lag2..32 */
        if (var < 1e-8f) var = 1e-8f;
        float acf1 = 0.0f;
        for (int n = 0; n < 63; n++) acf1 += xc[n] * xc[n+1];
        feats[25] = acf1 / (63.0f * var);

        float max_acf = 0.0f;
        for (int lag = 2; lag <= 32; lag++) {
            float acf = 0.0f;
            for (int n = 0; n < 64 - lag; n++) acf += xc[n] * xc[n+lag];
            acf /= ((64 - lag) * var);
            if (acf > max_acf) max_acf = acf;
        }
        feats[26] = max_acf;

        /* Features 27-28: kurtosis (excess), skewness */
        float m3 = 0.0f, m4 = 0.0f;
        for (int n = 0; n < 64; n++) {
            float d = xc[n] - mean;
            float d2 = d*d;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m3 /= 64.0f; m4 /= 64.0f;
        float std3 = var * std;
        float std4 = var * var;
        feats[28] = m3 / (std3 + 1e-8f);          /* skew */
        feats[27] = m4 / (std4 + 1e-8f) - 3.0f;   /* excess kurtosis */

        /* Features 29-30: frac > mean+2std, frac < mean-2std */
        float hi = mean + 2.0f * std;
        float lo = mean - 2.0f * std;
        int cnt_hi = 0, cnt_lo = 0;
        for (int n = 0; n < 64; n++) {
            if (xc[n] > hi) cnt_hi++;
            if (xc[n] < lo) cnt_lo++;
        }
        feats[29] = cnt_hi / 64.0f;
        feats[30] = cnt_lo / 64.0f;

        /* Feature 31: linear slope */
        float slope_num = 0.0f;
        for (int n = 0; n < 64; n++) slope_num += (n - 31.5f) * xc[n];
        feats[31] = slope_num / 21840.0f;

        /* Normalize features */
        for (int f = 0; f < 32; f++) {
            feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }

        /* MLP forward: hidden = ReLU(feats @ W1 + b1) */
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int f = 0; f < 32; f++) acc += feats[f] * W1[f*16 + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        /* Output logits = hidden @ W2 + b2 */
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden[h] * W2[h*2 + c];
            logits[c] = acc;
        }
        /* Argmax (first max wins) */
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```