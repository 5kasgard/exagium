```hypothesis
Family: signal-feat (signal features + logistic regression). The data are quantized noisy sinusoids where anomalies are spikes, level shifts, or frequency changes. Hand-crafted signal features (mean, std, max-diff, zero-crossings, autocorr, spectral flatness) directly capture these perturbations. A linear classifier on 16 features is extremely fast at inference and should beat label-linear (0.9695) by exploiting domain structure. Failure: dev accuracy ≤ 0.970.
```
```python
"""signal-feat: signal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (16): mean, std, max|diff|, zero-cross rate, mean|diff|, diff-std,
  acf[1], acf[2], acf[4], spectral centroid, spectral flatness, high-freq energy,
  low-freq energy, peak-to-peak, skewness, kurtosis.
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100).
Weights: magic 0x53464546, d=16, C=2; float32 W[16][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53464546  # 'SFEF'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 16) float32 features."""
    n = X_bytes.shape[0]
    # Convert back to approximate signal: x = (byte/255)*8 - 4
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)
    feats = np.zeros((n, 16), dtype=np.float32)
    
    # 0: mean (level shift)
    feats[:, 0] = x.mean(axis=1)
    # 1: std (amplitude)
    feats[:, 1] = x.std(axis=1)
    # 2: max absolute diff (spike)
    diff = np.diff(x, axis=1)
    feats[:, 2] = np.abs(diff).max(axis=1)
    # 3: zero crossing rate (frequency)
    signs = np.sign(x)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    feats[:, 3] = zc / 63.0
    # 4: mean absolute diff (roughness)
    feats[:, 4] = np.abs(diff).mean(axis=1)
    # 5: std of diff
    feats[:, 5] = diff.std(axis=1)
    # 6,7,8: autocorrelation at lags 1,2,4
    for idx, lag in enumerate([1, 2, 4]):
        if lag < 64:
            num = (x[:, :-lag] * x[:, lag:]).mean(axis=1)
            den = (x * x).mean(axis=1) + 1e-8
            feats[:, 6 + idx] = num / den
    # 9: spectral centroid (via simple FFT)
    # 10: spectral flatness
    # 11: high-freq energy (bins 8-31)
    # 12: low-freq energy (bins 1-7)
    fft = np.fft.rfft(x, axis=1)  # (n, 33)
    mag = np.abs(fft) + 1e-8
    pow_spec = mag * mag
    freqs = np.arange(33, dtype=np.float32)
    total_pow = pow_spec.sum(axis=1) + 1e-8
    feats[:, 9] = (freqs * pow_spec).sum(axis=1) / total_pow  # centroid
    # flatness: geometric mean / arithmetic mean
    log_pow = np.log(pow_spec)
    geo_mean = np.exp(log_pow.mean(axis=1))
    arith_mean = pow_spec.mean(axis=1)
    feats[:, 10] = geo_mean / (arith_mean + 1e-8)
    feats[:, 11] = pow_spec[:, 8:].sum(axis=1) / total_pow  # high freq
    feats[:, 12] = pow_spec[:, 1:8].sum(axis=1) / total_pow  # low freq
    # 13: peak-to-peak
    feats[:, 13] = x.max(axis=1) - x.min(axis=1)
    # 14: skewness
    x_centered = x - x.mean(axis=1, keepdims=True)
    m3 = (x_centered ** 3).mean(axis=1)
    m2 = (x_centered ** 2).mean(axis=1) + 1e-8
    feats[:, 14] = m3 / (m2 ** 1.5)
    # 15: kurtosis (excess)
    m4 = (x_centered ** 4).mean(axis=1)
    feats[:, 15] = m4 / (m2 ** 2) - 3.0
    
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    # Extract features
    Z = extract_features(X_bytes)  # (n, 16)
    n, k = Z.shape  # k = 16
    
    # Standardize features (per feature)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    Z = Z.astype(np.float32)
    
    # Logistic regression weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            
            # Forward + softmax + gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)  # (batch, C)
            
            # Gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            
            # Adam update
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    
    # Weights file: magic, d, C; then W[d][C], b[C], mu[d], sd[d] (all float32 LE)
    # We need mu and sd for inference standardization
    out = struct.pack("<3i", MAGIC, k, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* signal-feat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1).
 * Weights: magic 0x53464546, d=16, C=2; float32 W[d][C], b[C], mu[d], sd[d]. */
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

// Minimal FFT for 64 real points -> 33 complex bins (radix-2, decimation-in-time)
static void fft64_real(const float x[64], float re[33], float im[33]) {
    // Bit-reversal permutation for 64 points
    float Xre[64], Xim[64];
    for (int i = 0; i < 64; i++) {
        int rev = 0;
        for (int b = 0; b < 6; b++) if (i & (1 << b)) rev |= 1 << (5 - b);
        Xre[rev] = x[i];
        Xim[rev] = 0.0f;
    }
    // Cooley-Tukey
    for (int len = 2; len <= 64; len <<= 1) {
        float angle = -2.0f * 3.14159265358979323846f / len;
        float wlen_re = cosf(angle), wlen_im = sinf(angle);
        for (int i = 0; i < 64; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < len/2; j++) {
                int u = i + j, v = i + j + len/2;
                float t_re = w_re * Xre[v] - w_im * Xim[v];
                float t_im = w_re * Xim[v] + w_im * Xre[v];
                Xre[v] = Xre[u] - t_re;
                Xim[v] = Xim[u] - t_im;
                Xre[u] = Xre[u] + t_re;
                Xim[u] = Xim[u] + t_im;
                // multiply w by wlen
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                float nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re; w_im = nw_im;
            }
        }
    }
    // Output first 33 bins (0..32) for real input
    for (int i = 0; i < 33; i++) {
        re[i] = Xre[i];
        im[i] = Xim[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53464546) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (d * C + C + d + d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + d * C;
    const float *mu = b + C;
    const float *sd = mu + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    float feat[16];
    float logits[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        // Convert to float signal: x = (byte/255)*8 - 4
        float sig[64];
        for (int j = 0; j < 64; j++) {
            sig[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        
        // Feature extraction
        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += sig[j];
        feat[0] = sum / 64.0f;
        
        // 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = sig[j] - feat[0];
            var += d * d;
        }
        feat[1] = sqrtf(var / 64.0f);
        
        // 2: max|diff|, 4: mean|diff|, 5: std(diff)
        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f, sum_diff = 0.0f, sum_diff2 = 0.0f;
        float diff_arr[63];
        for (int j = 0; j < 63; j++) {
            float d = sig[j+1] - sig[j];
            diff_arr[j] = d;
            float ad = fabsf(d);
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_abs_diff += ad;
            sum_diff += d;
            sum_diff2 += d * d;
        }
        feat[2] = max_abs_diff;
        feat[4] = sum_abs_diff / 63.0f;
        float diff_mean = sum_diff / 63.0f;
        feat[5] = sqrtf(fmaxf(0.0f, sum_diff2 / 63.0f - diff_mean * diff_mean));
        
        // 3: zero crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            if ((sig[j] >= 0 && sig[j+1] < 0) || (sig[j] < 0 && sig[j+1] >= 0)) zc++;
        }
        feat[3] = zc / 63.0f;
        
        // 6,7,8: autocorr at lags 1,2,4
        float mean_sq = 0.0f;
        for (int j = 0; j < 64; j++) mean_sq += sig[j] * sig[j];
        mean_sq /= 64.0f;
        for (int fi = 0; fi < 3; fi++) {
            int lag = (fi == 0) ? 1 : (fi == 1 ? 2 : 4);
            float acf_num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) acf_num += sig[j] * sig[j + lag];
            acf_num /= (64 - lag);
            feat[6 + fi] = acf_num / (mean_sq + 1e-8f);
        }
        
        // 9-12: spectral features via FFT
        float re[33], im[33];
        fft64_real(sig, re, im);
        float pow_spec[33];
        float total_pow = 0.0f;
        for (int j = 0; j < 33; j++) {
            pow_spec[j] = re[j]*re[j] + im[j]*im[j];
            total_pow += pow_spec[j];
        }
        total_pow += 1e-8f;
        
        // 9: spectral centroid
        float centroid_num = 0.0f;
        for (int j = 0; j < 33; j++) centroid_num += j * pow_spec[j];
        feat[9] = centroid_num / total_pow;
        
        // 10: spectral flatness
        float log_sum = 0.0f;
        for (int j = 0; j < 33; j++) log_sum += logf(pow_spec[j] + 1e-8f);
        float geo_mean = expf(log_sum / 33.0f);
        float arith_mean = total_pow / 33.0f;
        feat[10] = geo_mean / (arith_mean + 1e-8f);
        
        // 11: high-freq energy (bins 8-32)
        // 12: low-freq energy (bins 1-7)
        float high_pow = 0.0f, low_pow = 0.0f;
        for (int j = 8; j < 33; j++) high_pow += pow_spec[j];
        for (int j = 1; j < 8; j++) low_pow += pow_spec[j];
        feat[11] = high_pow / total_pow;
        feat[12] = low_pow / total_pow;
        
        // 13: peak-to-peak
        float mn = sig[0], mx = sig[0];
        for (int j = 1; j < 64; j++) {
            if (sig[j] < mn) mn = sig[j];
            if (sig[j] > mx) mx = sig[j];
        }
        feat[13] = mx - mn;
        
        // 14: skewness, 15: kurtosis (excess)
        float m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = sig[j] - feat[0];
            float d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m2 /= 64.0f; m3 /= 64.0f; m4 /= 64.0f;
        float m2_15 = m2 * sqrtf(m2 + 1e-8f);
        feat[14] = m3 / (m2_15 + 1e-8f);
        feat[15] = m4 / (m2 * m2 + 1e-8f) - 3.0f;
        
        // Standardize features
        for (int j = 0; j < 16; j++) {
            feat[j] = (feat[j] - mu[j]) / sd[j];
        }
        
        // Logistic regression: logits = feat @ W + b
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < 16; j++) {
            logits[0] += feat[j] * W[j * 2 + 0];
            logits[1] += feat[j] * W[j * 2 + 1];
        }
        
        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```