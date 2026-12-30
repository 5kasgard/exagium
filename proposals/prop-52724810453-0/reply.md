```hypothesis
Family: feat-logreg (handcrafted features + logistic regression). The anomaly task involves 64-sample sinusoids with three anomaly types (spike, level shift, frequency change). Handcrafted time-domain and frequency-domain features (differences, DFT magnitudes, autocorrelations, quantiles, peak stats) directly capture these patterns. A linear classifier on 30 features should match or beat MLP accuracy at far lower inference cost (no hidden layer, just feature extraction + dot product). Failure would be dev accuracy < 0.97 or inference cost > 20000 instructions/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (n, 64) uint8
    n = x.shape[0]
    x_f = x.astype(np.float32)
    x_c = x_f - x_f.mean(axis=1, keepdims=True)
    
    feats = []
    # 0-5: basic stats
    feats.append(x_f.mean(axis=1))
    feats.append(x_f.std(axis=1))
    feats.append(x_f.min(axis=1))
    feats.append(x_f.max(axis=1))
    feats.append(np.percentile(x_f, 50, axis=1))
    feats.append(np.percentile(x_f, 75, axis=1) - np.percentile(x_f, 25, axis=1))
    
    # 6-11: difference features
    diff1 = np.diff(x_f, axis=1)
    feats.append(diff1.mean(axis=1))
    feats.append(diff1.std(axis=1))
    feats.append(np.abs(diff1).max(axis=1))
    diff2 = np.diff(diff1, axis=1)
    feats.append(diff2.mean(axis=1))
    feats.append(diff2.std(axis=1))
    feats.append(np.abs(diff2).max(axis=1))
    
    # 12-17: DFT magnitudes (first 6 bins of rfft)
    fft = np.fft.rfft(x_c, axis=1)
    mag = np.abs(fft)
    for i in range(6):
        feats.append(mag[:, i] if i < mag.shape[1] else np.zeros(n))
    
    # 18-19: autocorrelation lag 1, 2
    var = x_c.var(axis=1) + 1e-8
    feats.append((x_c[:, :-1] * x_c[:, 1:]).sum(axis=1) / (63 * var))
    feats.append((x_c[:, :-2] * x_c[:, 2:]).sum(axis=1) / (62 * var))
    
    # 20: zero-crossing rate
    zc = ((x_c[:, :-1] * x_c[:, 1:]) < 0).sum(axis=1) / 63.0
    feats.append(zc)
    
    # 21-22: skewness, excess kurtosis
    std = x_f.std(axis=1) + 1e-8
    z = (x_f - x_f.mean(axis=1, keepdims=True)) / std[:, None]
    feats.append((z**3).mean(axis=1))
    feats.append((z**4).mean(axis=1) - 3)
    
    # 23: energy
    feats.append((x_c**2).sum(axis=1))
    
    # 24: spectral centroid (bins 1-32)
    freqs = np.arange(mag.shape[1])
    feats.append((mag[:, 1:] * freqs[1:]).sum(axis=1) / (mag[:, 1:].sum(axis=1) + 1e-8))
    
    # 25: spectral rolloff (85%)
    cumsum = np.cumsum(mag[:, 1:], axis=1)
    total = mag[:, 1:].sum(axis=1, keepdims=True)
    rolloff_idx = np.argmax(cumsum >= 0.85 * total, axis=1) + 1  # +1 because we skipped DC
    feats.append(rolloff_idx.astype(np.float32))
    
    # 26: high/low freq ratio (bins 10-32 vs 1-9)
    low = mag[:, 1:10].sum(axis=1)
    high = mag[:, 10:].sum(axis=1)
    feats.append(high / (low + 1e-8))
    
    # 27-29: peak features on original signal
    peaks = (x_f[:, :-2] < x_f[:, 1:-1]) & (x_f[:, 1:-1] > x_f[:, 2:])
    n_peaks = peaks.sum(axis=1)
    feats.append(n_peaks.astype(np.float32))
    peak_heights = []
    for i in range(n):
        peak_idx = np.where(peaks[i])[0] + 1
        if len(peak_idx) > 0:
            h = (x_f[i, peak_idx] - x_f[i].mean()).mean()
        else:
            h = 0.0
        peak_heights.append(h)
    feats.append(np.array(peak_heights))
    # outlier fraction
    feats.append(((x_f - x_f.mean(axis=1, keepdims=True)) > 2 * std[:, None]).sum(axis=1) / 64.0)
    
    return np.stack(feats, axis=1).astype(np.float32)  # (n, 30)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    Z = extract_features(X_bytes)
    n, F = Z.shape
    assert F == 30
    
    rng = np.random.default_rng(SEED)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z_norm = (Z - mu) / sd
    
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            S = z @ W + b
            g = softmax_grad(S, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    
    # Magic: 0x464C4F47 ("FLOG")
    out = struct.pack("<4i", 0x464C4F47, F, C, 0)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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

static void extract_features(const unsigned char *x, float *feat, const float *mu, const float *sd) {
    float xf[64];
    float sum = 0, sum2 = 0;
    float minv = 255, maxv = 0;
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        xf[i] = v;
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = sqrtf(var > 0 ? var : 1e-8f);
    
    // Sort for percentiles
    float sorted[64];
    memcpy(sorted, xf, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = key;
    }
    // Linear interpolation for percentiles (matching numpy default)
    float median = (sorted[31] + sorted[32]) * 0.5f;
    float q25 = sorted[15] + 0.75f * (sorted[16] - sorted[15]);
    float q75 = sorted[47] + 0.25f * (sorted[48] - sorted[47]);
    
    float raw[30];
    raw[0] = mean;
    raw[1] = std;
    raw[2] = minv;
    raw[3] = maxv;
    raw[4] = median;
    raw[5] = q75 - q25;
    
    // Differences
    float diff1[63], diff2[62];
    float sum_d1 = 0, sum_d1_2 = 0, max_abs_d1 = 0;
    for (int i = 0; i < 63; i++) {
        float d = xf[i + 1] - xf[i];
        diff1[i] = d;
        sum_d1 += d;
        sum_d1_2 += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    raw[6] = sum_d1 / 63.0f;
    raw[7] = sqrtf(fmaxf(0, sum_d1_2 / 63.0f - raw[6] * raw[6]));
    raw[8] = max_abs_d1;
    
    float sum_d2 = 0, sum_d2_2 = 0, max_abs_d2 = 0;
    for (int i = 0; i < 62; i++) {
        float d = diff1[i + 1] - diff1[i];
        diff2[i] = d;
        sum_d2 += d;
        sum_d2_2 += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    raw[9] = sum_d2 / 62.0f;
    raw[10] = sqrtf(fmaxf(0, sum_d2_2 / 62.0f - raw[9] * raw[9]));
    raw[11] = max_abs_d2;
    
    // Centered signal
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    
    // DFT for 33 bins (0..32)
    const float PI = 3.14159265358979323846f;
    float mag[33];
    for (int k = 0; k <= 32; k++) {
        float re = 0, im = 0;
        float wk = 2 * PI * k / 64.0f;
        for (int n = 0; n < 64; n++) {
            float angle = wk * n;
            re += xc[n] * cosf(angle);
            im -= xc[n] * sinf(angle);
        }
        mag[k] = sqrtf(re * re + im * im);
    }
    // First 6 bins (0..5)
    for (int k = 0; k < 6; k++) raw[12 + k] = mag[k];
    
    // Autocorrelation lag 1, 2
    float var_xc = 0;
    for (int i = 0; i < 64; i++) var_xc += xc[i] * xc[i];
    var_xc /= 64.0f;
    if (var_xc < 1e-8f) var_xc = 1e-8f;
    float ac1 = 0, ac2 = 0;
    for (int i = 0; i < 63; i++) ac1 += xc[i] * xc[i + 1];
    for (int i = 0; i < 62; i++) ac2 += xc[i] * xc[i + 2];
    raw[18] = ac1 / (63.0f * var_xc);
    raw[19] = ac2 / (62.0f * var_xc);
    
    // Zero-crossing rate
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i + 1] < 0) zc++;
    raw[20] = zc / 63.0f;
    
    // Skewness, kurtosis
    float skew = 0, kurt = 0;
    for (int i = 0; i < 64; i++) {
        float z = xc[i] / std;
        float z2 = z * z;
        skew += z * z2;
        kurt += z2 * z2;
    }
    raw[21] = skew / 64.0f;
    raw[22] = kurt / 64.0f - 3.0f;
    
    // Energy
    float energy = 0;
    for (int i = 0; i < 64; i++) energy += xc[i] * xc[i];
    raw[23] = energy;
    
    // Spectral centroid (bins 1..32)
    float mag_sum = 0, centroid_num = 0;
    for (int k = 1; k <= 32; k++) {
        mag_sum += mag[k];
        centroid_num += k * mag[k];
    }
    raw[24] = (mag_sum > 0) ? centroid_num / mag_sum : 0;
    
    // Spectral rolloff (85%)
    float cumsum = 0, target = 0.85f * mag_sum;
    int rolloff = 32;
    for (int k = 1; k <= 32; k++) {
        cumsum += mag[k];
        if (cumsum >= target) { rolloff = k; break; }
    }
    raw[25] = (float)rolloff;
    
    // High/low ratio
    float low = 0, high = 0;
    for (int k = 1; k <= 9; k++) low += mag[k];
    for (int k = 10; k <= 32; k++) high += mag[k];
    raw[26] = high / (low + 1e-8f);
    
    // Peak detection on original signal
    int n_peaks = 0;
    float peak_height_sum = 0;
    for (int i = 1; i < 63; i++) {
        if (xf[i - 1] < xf[i] && xf[i] > xf[i + 1]) {
            n_peaks++;
            peak_height_sum += xf[i] - mean;
        }
    }
    raw[27] = (float)n_peaks;
    raw[28] = (n_peaks > 0) ? peak_height_sum / n_peaks : 0.0f;
    
    // Outlier fraction
    int outliers = 0;
    float threshold = mean + 2.0f * std;
    for (int i = 0; i < 64; i++) if (xf[i] > threshold) outliers++;
    raw[29] = outliers / 64.0f;
    
    // Normalize
    for (int i = 0; i < 30; i++) {
        feat[i] = (raw[i] - mu[i]) / sd[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464C4F47) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 30 || C != 2) { fprintf(stderr, "bad weights dims %d %d\n", F, C); return 3; }
    long expected = 16 + 4L * (F * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[30], scores[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat, mu, sd);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float v = feat[f];
            for (int c = 0; c < C; c++) scores[c] += v * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```