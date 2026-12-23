```hypothesis
Family: label-featlogreg. Compute 10 hand-crafted features per 64-sample window (mean, std, min, max, max/mean abs diff, zero crossings, lag-1 autocorrelation, FFT peak magnitude and frequency) then train a binary logistic regression with L2 regularization. Anomalies (spike, level shift, frequency change) directly affect these features, so a linear model on them should outperform a linear model on raw bytes. If dev accuracy does not beat label-linear, the raw byte representation is already sufficient or the features lack discriminative power.
```

```python
"""label-featlogreg: feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 10
MAGIC = 0x46454C31  # 'FEL1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(b):
    # (x+4)/8*255 = b  => x = b/255*8 - 4
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(x):
    # x: (64,) float32
    n = x.shape[0]
    mean = x.mean()
    std = x.std()
    mx = x.max()
    mn = x.min()
    diff = x[1:] - x[:-1]
    abs_diff = np.abs(diff)
    max_abs_diff = abs_diff.max()
    mean_abs_diff = abs_diff.mean()
    # zero crossings after removing mean
    xc = x - mean
    zero_cross = ((xc[:-1] * xc[1:]) < 0).sum()
    # lag-1 autocorrelation
    if std > 1e-8:
        autocorr = (xc[:-1] * xc[1:]).sum() / (xc * xc).sum()
    else:
        autocorr = 0.0
    # FFT peak magnitude and frequency (bins 1..31)
    fft = np.fft.rfft(x)
    mag = np.abs(fft[1:32])  # exclude DC (bin 0) and Nyquist (bin 32)
    peak_idx = mag.argmax()  # 0..30 corresponds to bin 1..31
    peak_mag = mag[peak_idx]
    peak_freq = (peak_idx + 1) / 31.0  # normalized 0..1
    return np.array([
        mean, std, mx, mn,
        max_abs_diff, mean_abs_diff,
        float(zero_cross), autocorr,
        peak_mag, peak_freq
    ], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features
    X_feat = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        X_feat[i] = compute_features(x)

    # Normalize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = (X_feat - feat_mean) / feat_std

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = rng.uniform(-0.01, 0.01, N_FEAT).astype(np.float32)
    b = np.float32(0.0)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_norm[idx], y[idx]
            logits = z @ W + b
            # sigmoid
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yy
            gW = (z.T @ grad) / len(yy) + L2 * W
            gb = grad.mean()
            grads = [gW.astype(np.float32), np.float32(gb)]
            t += 1
            for i, (p_arr, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p_arr -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    out = struct.pack("<2i", MAGIC, N_FEAT)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlogreg inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4 + 4 + 10*4*3 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x46454C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (nfeat != 10) { fprintf(stderr, "bad nfeat\n"); return 3; }
    const float *ptr = (const float *)(wb + 8);
    float feat_mean[10], feat_std[10], weight[10], bias;
    memcpy(feat_mean, ptr, 10*sizeof(float)); ptr += 10;
    memcpy(feat_std, ptr, 10*sizeof(float)); ptr += 10;
    memcpy(weight, ptr, 10*sizeof(float)); ptr += 10;
    bias = *ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute DFT cos/sin tables for k=1..31, n=0..63
    float cos_table[31][64], sin_table[31][64];
    for (int k = 1; k <= 31; k++) {
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * M_PI * k * n / 64.0f;
            cos_table[k-1][n] = cosf(angle);
            sin_table[k-1][n] = -sinf(angle);  // DFT convention
        }
    }

    float xf[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Dequantize
        for (int j = 0; j < 64; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // Features
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float std = 0.0f, mx = xf[0], mn = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            std += d * d;
            if (xf[j] > mx) mx = xf[j];
            if (xf[j] < mn) mn = xf[j];
        }
        std = sqrtf(std / 64.0f);
        float max_abs_diff = 0.0f, mean_abs_diff = 0.0f;
        int zero_cross = 0;
        float autocorr_num = 0.0f, autocorr_den = 0.0f;
        for (int j = 0; j < 63; j++) {
            float diff = xf[j+1] - xf[j];
            float ad = fabsf(diff);
            if (ad > max_abs_diff) max_abs_diff = ad;
            mean_abs_diff += ad;
            float xc1 = xf[j] - mean;
            float xc2 = xf[j+1] - mean;
            if (xc1 * xc2 < 0) zero_cross++;
            autocorr_num += xc1 * xc2;
            autocorr_den += xc1 * xc1;
        }
        mean_abs_diff /= 63.0f;
        float autocorr = (autocorr_den > 1e-8f) ? autocorr_num / autocorr_den : 0.0f;
        // FFT peak
        float peak_mag = 0.0f;
        int peak_k = 1;
        for (int kk = 1; kk <= 31; kk++) {
            float real = 0.0f, imag = 0.0f;
            for (int n = 0; n < 64; n++) {
                real += xf[n] * cos_table[kk-1][n];
                imag += xf[n] * sin_table[kk-1][n];
            }
            float mag = sqrtf(real*real + imag*imag);
            if (mag > peak_mag) { peak_mag = mag; peak_k = kk; }
        }
        float peak_freq = peak_k / 31.0f;

        // Assemble feature vector
        float feats[10] = {mean, std, mx, mn, max_abs_diff, mean_abs_diff,
                           (float)zero_cross, autocorr, peak_mag, peak_freq};
        // Normalize and compute logit
        float logit = bias;
        for (int f = 0; f < 10; f++) {
            float norm = (feats[f] - feat_mean[f]) / feat_std[f];
            logit += weight[f] * norm;
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```