```hypothesis
Family: label-tslinear (time-series linear with engineered features).
Why: Anomalies (spikes, level shifts, frequency changes) in 64-sample sinusoids create distinctive signatures in temporal derivatives and low-frequency spectral content that a per-byte linear model cannot capture. A linear classifier on 25 handcrafted features (stats, differences, FFT magnitudes, autocorrelations) should separate classes cleanly with minimal inference cost.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference >2× label-linear cycles.
```
```python
"""label-tslinear: linear model on engineered time-series features.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (25): mean, std, min, max, range, mad, skew, kurtosis of signal;
mean, std, max_abs of 1st diff; mean, std, max_abs of 2nd diff;
FFT mag at bins 1-4, total energy, spectral centroid;
zero crossings, peak count; autocorr lags 1-3.
Standardized on train. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Export: magic 0x54534C31, n_feat, float32 mean[n_feat], std[n_feat], W[n_feat*2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534C31  # "TSL1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_signal(b):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (b.astype(np.float32) / 255.0 * 8.0) - 4.0


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, 25), dtype=np.float32)
    for i in range(n):
        s = bytes_to_signal(X_bytes[i])
        ds = np.diff(s)
        dds = np.diff(ds)
        # 0-7: signal stats
        feats[i, 0] = s.mean()
        feats[i, 1] = s.std()
        feats[i, 2] = s.min()
        feats[i, 3] = s.max()
        feats[i, 4] = s.max() - s.min()
        feats[i, 5] = np.median(np.abs(s - np.median(s)))  # MAD
        m3 = ((s - s.mean()) ** 3).mean()
        m4 = ((s - s.mean()) ** 4).mean()
        sd = s.std() or 1.0
        feats[i, 6] = m3 / (sd ** 3)  # skew
        feats[i, 7] = m4 / (sd ** 4) - 3.0  # kurtosis
        # 8-10: 1st diff
        feats[i, 8] = ds.mean()
        feats[i, 9] = ds.std()
        feats[i, 10] = np.abs(ds).max()
        # 11-13: 2nd diff
        feats[i, 11] = dds.mean()
        feats[i, 12] = dds.std()
        feats[i, 13] = np.abs(dds).max()
        # 14-17: FFT mags bins 1-4 (real FFT of 64)
        fft = np.fft.rfft(s)
        mags = np.abs(fft)
        feats[i, 14] = mags[1] if len(mags) > 1 else 0
        feats[i, 15] = mags[2] if len(mags) > 2 else 0
        feats[i, 16] = mags[3] if len(mags) > 3 else 0
        feats[i, 17] = mags[4] if len(mags) > 4 else 0
        # 18: total energy, 19: spectral centroid
        feats[i, 18] = (mags ** 2).sum()
        if feats[i, 18] > 0:
            bins = np.arange(len(mags))
            feats[i, 19] = (bins * mags ** 2).sum() / feats[i, 18]
        else:
            feats[i, 19] = 0
        # 20: zero crossings
        feats[i, 20] = np.sum((s[:-1] * s[1:]) < 0)
        # 21: peak count (local maxima)
        peaks = (s[1:-1] > s[:-2]) & (s[1:-1] > s[2:])
        feats[i, 21] = np.sum(peaks)
        # 22-24: autocorr lags 1-3
        for lag in (1, 2, 3):
            if lag < len(s):
                c = np.corrcoef(s[:-lag], s[lag:])[0, 1]
                feats[i, 21 + lag] = c if not np.isnan(c) else 0.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Split: last 20% for tuning (not used for HP selection here, fixed HPs)
    split = int(n * 0.8)
    # We'll train on all data as per final model, but could use split for early stopping.
    # For determinism, train on all with fixed epochs.

    Z = extract_features(X_bytes)
    # Standardize
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    k = Z.shape[1]
    rng = np.random.default_rng(SEED)
    # Linear: W[k, C], b[C]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, n_feat, mean[25], std[25], W[25*2], b[2]
    out = struct.pack("<2i", MAGIC, k)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tslinear infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (argmax of 2-class softmax).
 * Weights: magic 0x54534C31, int32 n_feat, float32 mean[n], std[n], W[n*2], b[2]. */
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

/* 64-point real FFT (radix-2, in-place, returns magnitudes in first 33 bins). */
static void rfft64(float *x, float *mag) {
    // Bit-reverse permutation for 64 complex (but we do real-optimized: pack into 32 complex)
    // Simpler: use naive DFT for 64 points since it's only 64*64=4096 ops, very fast.
    // But let's do a simple Cooley-Tukey for real input.
    // Actually, for 64 points and only need first few bins, use Goertzel for bins 1-4 + energy.
    // However, we also need spectral centroid (weighted by bin). Let's do full real FFT via standard algorithm.
    // We'll implement a standard iterative radix-2 real FFT.
    // Input x[64] real. Output complex X[33] (0..32).
    // Use temporary complex array of size 32.
    float re[32], im[32];
    // Pack: even indices -> re, odd -> im of size-32 complex array
    for (int i = 0; i < 32; i++) {
        re[i] = x[2*i];
        im[i] = x[2*i + 1];
    }
    // FFT of size 32 on packed array
    // Bit-reverse
    for (int i = 0, j = 0; i < 32; i++) {
        if (i < j) { float tr = re[i]; re[i] = re[j]; re[j] = tr; tr = im[i]; im[i] = im[j]; im[j] = tr; }
        int bit = 16;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
    }
    // Cooley-Tukey
    for (int len = 2; len <= 32; len <<= 1) {
        float ang = -2 * M_PI / len;
        float wlen_re = cosf(ang), wlen_im = sinf(ang);
        for (int i = 0; i < 32; i += len) {
            float w_re = 1, w_im = 0;
            for (int j = 0; j < len/2; j++) {
                int u = i + j, v = i + j + len/2;
                float tr = re[v] * w_re - im[v] * w_im;
                float ti = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - tr; im[v] = im[u] - ti;
                re[u] = re[u] + tr; im[u] = im[u] + ti;
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
            }
        }
    }
    // Now unpack to get 64-point real FFT first 33 bins
    // X[k] = 0.5 * (Z[k] + conj(Z[(N/2)-k])) for k=0..N/2, with Z the 32-point FFT
    // But we need magnitudes for bins 0..32.
    // For real FFT of 64, bins 0 and 32 are real.
    // Standard unpack:
    mag[0] = fabsf(re[0] + im[0]); // bin 0 (DC)
    for (int k = 1; k < 32; k++) {
        float re_k = re[k], im_k = im[k];
        float re_nk = re[32 - k], im_nk = -im[32 - k]; // conj
        float X_re = 0.5f * (re_k + re_nk);
        float X_im = 0.5f * (im_k + im_nk);
        mag[k] = sqrtf(X_re * X_re + X_im * X_im);
    }
    // bin 32 (Nyquist)
    mag[32] = fabsf(re[0] - im[0]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54534C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1];
    if (n_feat != 25) { fprintf(stderr, "unexpected n_feat %d\n", n_feat); return 3; }
    float *mean = (float *)(hd + 2);
    float *std = mean + n_feat;
    float *W = std + n_feat;
    float *b = W + (long)n_feat * 2;
    long expected = 8 + (long)n_feat * 4 * 3 + 8; // magic, n_feat, mean, std, W, b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float s[64], ds[63], dds[62];
    float mags[33];
    float feat[25];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Convert to signal
        for (int j = 0; j < 64; j++) s[j] = (xi[j] / 255.0f * 8.0f) - 4.0f;
        // Signal stats
        float sum = 0, sum2 = 0, minv = s[0], maxv = s[0];
        for (int j = 0; j < 64; j++) { sum += s[j]; sum2 += s[j]*s[j]; if (s[j] < minv) minv = s[j]; if (s[j] > maxv) maxv = s[j]; }
        float mean_s = sum / 64.0f;
        float var_s = sum2 / 64.0f - mean_s * mean_s;
        float std_s = sqrtf(var_s > 0 ? var_s : 1e-12f);
        feat[0] = mean_s;
        feat[1] = std_s;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;
        // MAD
        float median;
        {
            float sorted[64];
            memcpy(sorted, s, sizeof(sorted));
            for (int a = 0; a < 64; a++) for (int b = a+1; b < 64; b++) if (sorted[a] > sorted[b]) { float t=sorted[a]; sorted[a]=sorted[b]; sorted[b]=t; }
            median = (sorted[31] + sorted[32]) * 0.5f;
        }
        float mad_sum = 0;
        for (int j = 0; j < 64; j++) mad_sum += fabsf(s[j] - median);
        feat[5] = mad_sum / 64.0f;
        // Skew & kurtosis
        float m3 = 0, m4 = 0;
        for (int j = 0; j < 64; j++) { float d = s[j] - mean_s; m3 += d*d*d; m4 += d*d*d*d; }
        m3 /= 64.0f; m4 /= 64.0f;
        float std3 = std_s * std_s * std_s;
        float std4 = std3 * std_s;
        feat[6] = (std3 > 0) ? m3 / std3 : 0;
        feat[7] = (std4 > 0) ? m4 / std4 - 3.0f : -3.0f;
        // 1st diff
        for (int j = 0; j < 63; j++) ds[j] = s[j+1] - s[j];
        float sum_ds = 0, sum2_ds = 0, max_abs_ds = 0;
        for (int j = 0; j < 63; j++) { sum_ds += ds[j]; sum2_ds += ds[j]*ds[j]; float ad = fabsf(ds[j]); if (ad > max_abs_ds) max_abs_ds = ad; }
        feat[8] = sum_ds / 63.0f;
        feat[9] = sqrtf(fmaxf(0, sum2_ds / 63.0f - feat[8]*feat[8]));
        feat[10] = max_abs_ds;
        // 2nd diff
        for (int j = 0; j < 62; j++) dds[j] = ds[j+1] - ds[j];
        float sum_dds = 0, sum2_dds = 0, max_abs_dds = 0;
        for (int j = 0; j < 62; j++) { sum_dds += dds[j]; sum2_dds += dds[j]*dds[j]; float ad = fabsf(dds[j]); if (ad > max_abs_dds) max_abs_dds = ad; }
        feat[11] = sum_dds / 62.0f;
        feat[12] = sqrtf(fmaxf(0, sum2_dds / 62.0f - feat[11]*feat[11]));
        feat[13] = max_abs_dds;
        // FFT
        rfft64(s, mags);
        feat[14] = mags[1];
        feat[15] = mags[2];
        feat[16] = mags[3];
        feat[17] = mags[4];
        float energy = 0, centroid_num = 0;
        for (int b = 0; b < 33; b++) { float msq = mags[b]*mags[b]; energy += msq; centroid_num += b * msq; }
        feat[18] = energy;
        feat[19] = (energy > 0) ? centroid_num / energy : 0;
        // Zero crossings
        int zc = 0;
        for (int j = 0; j < 63; j++) if (s[j] * s[j+1] < 0) zc++;
        feat[20] = (float)zc;
        // Peaks
        int peaks = 0;
        for (int j = 1; j < 63; j++) if (s[j] > s[j-1] && s[j] > s[j+1]) peaks++;
        feat[21] = (float)peaks;
        // Autocorr lags 1-3
        for (int lag = 1; lag <= 3; lag++) {
            float num = 0, den1 = 0, den2 = 0;
            for (int j = 0; j < 64 - lag; j++) { float d1 = s[j] - mean_s; float d2 = s[j+lag] - mean_s; num += d1*d2; den1 += d1*d1; den2 += d2*d2; }
            feat[21 + lag] = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0;
        }
        // Standardize and classify
        for (int f = 0; f < 25; f++) feat[f] = (feat[f] - mean[f]) / std[f];
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 25; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```