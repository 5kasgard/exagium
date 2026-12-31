```hypothesis
Anomaly-specific time-domain features (robust statistics, difference moments, autocorrelation, peak counts) capture spikes, level shifts, and frequency changes better than per-byte linear weights. A tiny 2-layer ReLU MLP (32→16→2) on these features should exceed label-linear's 0.9695, targeting >0.975 dev accuracy at ~15k instructions/item. Failure: accuracy ≤0.970 or inference >25k instructions.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H1, H2 = 32, 16  # two hidden layers

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> (n, 32) float32 features"""
    n = X.shape[0]
    x = X.astype(np.float32)  # 0..255
    # Center and scale per sample for shift/scale invariance
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-6
    xc = (x - mu) / sd
    # Original scale features
    feats = []
    feats.append(mu)                    # 0: mean
    feats.append(sd)                    # 1: std
    feats.append(x.min(axis=1, keepdims=True))   # 2: min
    feats.append(x.max(axis=1, keepdims=True))   # 3: max
    feats.append(x.ptp(axis=1, keepdims=True))   # 4: peak-to-peak
    # First difference
    d1 = np.diff(x, axis=1)
    feats.append(d1.mean(axis=1, keepdims=True))         # 5: mean diff
    feats.append(d1.std(axis=1, keepdims=True))          # 6: std diff
    feats.append(np.abs(d1).max(axis=1, keepdims=True))  # 7: max |diff|
    feats.append(np.abs(d1).mean(axis=1, keepdims=True)) # 8: mean |diff|
    # Second difference (spike sensitivity)
    d2 = np.diff(d1, axis=1)
    feats.append(d2.std(axis=1, keepdims=True))          # 9: std d2
    feats.append(np.abs(d2).max(axis=1, keepdims=True))  # 10: max |d2|
    feats.append(np.abs(d2).mean(axis=1, keepdims=True)) # 11: mean |d2|
    # Zero-crossing rate of diff
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    feats.append(zc / 62.0)                                # 12: ZCR
    # Autocorrelation at lags 1,2,4,8,16 (on centered)
    for lag in (1, 2, 4, 8, 16):
        ac = (xc[:, :-lag] * xc[:, lag:]).mean(axis=1, keepdims=True)
        feats.append(ac)                                   # 13-17
    # Peak counts: samples beyond ±3σ (on centered)
    for thresh in (2.0, 3.0, 4.0):
        pk = (np.abs(xc) > thresh).sum(axis=1, keepdims=True).astype(np.float32)
        feats.append(pk / 64.0)                            # 18-20
    # Level shift: max cumulative sum of centered (CUSUM-like)
    cs = np.cumsum(xc, axis=1)
    feats.append((cs.max(axis=1) - cs.min(axis=1)).reshape(-1,1) / 64.0)  # 21
    # Energy in 4 frequency bands via simple DFT magnitudes (real only, 64-point)
    # Use first 32 DFT bins (real input), group into 4 bands of 8
    # Compute via dot products with precomputed cos/sin
    k = np.arange(64, dtype=np.float32)
    for band in range(4):
        lo, hi = band*8, (band+1)*8
        # Real part of DFT magnitude squared summed over band
        # |X[k]|^2 = (sum x[n]cos)^2 + (sum x[n]sin)^2
        cos_basis = np.cos(2*np.pi * np.outer(k, np.arange(lo, hi)) / 64)  # (64,8)
        sin_basis = np.sin(2*np.pi * np.outer(k, np.arange(lo, hi)) / 64)
        re = xc @ cos_basis  # (n,8)
        im = xc @ sin_basis
        pwr = (re*re + im*im).sum(axis=1, keepdims=True) / 64.0
        feats.append(pwr)                                  # 22-25
    # Spectral centroid (weighted by frequency)
    all_re = xc @ np.cos(2*np.pi * np.outer(k, np.arange(32)) / 64)
    all_im = xc @ np.sin(2*np.pi * np.outer(k, np.arange(32)) / 64)
    all_pwr = all_re*all_re + all_im*all_im
    centroid = (all_pwr * np.arange(32, dtype=np.float32)).sum(axis=1) / (all_pwr.sum(axis=1) + 1e-6)
    feats.append(centroid.reshape(-1,1) / 32.0)            # 26
    # Spectral flatness (geometric/arithmetic mean of power)
    geo = np.exp(np.log(all_pwr + 1e-12).mean(axis=1))
    ari = all_pwr.mean(axis=1)
    feats.append((geo / (ari + 1e-6)).reshape(-1,1))       # 27
    # Skewness and kurtosis of centered signal
    m3 = (xc**3).mean(axis=1, keepdims=True)
    m4 = (xc**4).mean(axis=1, keepdims=True)
    feats.append(m3 / (sd**3 + 1e-6))                      # 28: skew
    feats.append(m4 / (sd**4 + 1e-6) - 3.0)                # 29: excess kurtosis
    # Quantile features: 10th, 90th percentiles (approx via sorting)
    x_sort = np.sort(x, axis=1)
    feats.append(x_sort[:, 6:7].astype(np.float32))        # 30: ~10th pct
    feats.append(x_sort[:, 57:58].astype(np.float32))      # 31: ~90th pct
    F = np.concatenate(feats, axis=1)
    assert F.shape == (n, 32), f"got {F.shape}"
    return F.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_features(X)
    n, k = Z.shape
    assert k == 32
    rng = np.random.default_rng(SEED)
    # Init: Xavier for ReLU
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32); b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32); b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32); b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            # Softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g3 = (probs / len(yy)).astype(np.float32)
            # Backprop
            gh2 = g3 @ W3.T
            gh2[a2 <= 0] = 0
            g2 = (h1.T @ gh2 + L2 * W2).astype(np.float32)
            gb2 = gh2.sum(axis=0).astype(np.float32)
            gh1 = gh2 @ W2.T
            gh1[a1 <= 0] = 0
            g1 = (z.T @ gh1 + L2 * W1).astype(np.float32)
            gb1 = gh1.sum(axis=0).astype(np.float32)
            g3w = (h2.T @ g3 + L2 * W3).astype(np.float32)
            g3b = g3.sum(axis=0).astype(np.float32)
            grads = [g1, gb1, g2, gb2, g3w, g3b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Export: magic, d=32, H1, H2, C; then W1,b1, W2,b2, W3,b3 all float32 little-endian
    magic = 0x414E4F46  # 'ANOF'
    out = struct.pack("<5i", magic, 32, H1, H2, C)
    for p in params:
        out += p.astype("<f4").tobytes()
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

// Fast approximate sort for 64 elements (insertion sort, small n)
static void sort64(float *a) {
    for (int i = 1; i < 64; i++) {
        float v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j+1] = a[j]; j--; }
        a[j+1] = v;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 32 || H1 != 32 || H2 != 16 || C != 2) { fprintf(stderr, "bad arch\n"); return 3; }
    long expected = 20 + 4L * ((long)d*H1 + H1 + (long)H1*H2 + H2 + (long)H2*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + (long)d * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32];
    float h1[32], h2[16], logits[2];
    float xf[64], xc[64];
    float cos32[32][64], sin32[32][64];
    // Precompute DFT bases for 32 bins
    for (int k = 0; k < 32; k++) {
        for (int n = 0; n < 64; n++) {
            float ang = 2.0f * M_PI * k * n / 64.0f;
            cos32[k][n] = cosf(ang);
            sin32[k][n] = sinf(ang);
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Load and convert to float
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        // Mean, std
        float mu = 0.0f;
        for (int j = 0; j < 64; j++) mu += xf[j];
        mu /= 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mu; var += d*d; xc[j] = d; }
        var /= 64.0f;
        float sd = sqrtf(var) + 1e-6f;
        for (int j = 0; j < 64; j++) xc[j] /= sd;
        // Features
        int f = 0;
        feat[f++] = mu;
        feat[f++] = sd;
        float mn = xf[0], mx = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < mn) mn = xf[j]; if (xf[j] > mx) mx = xf[j]; }
        feat[f++] = mn; feat[f++] = mx; feat[f++] = mx - mn;
        // First diff
        float d1[63];
        float sum_d1 = 0, sum_ad1 = 0, max_ad1 = 0, var_d1 = 0;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            sum_d1 += d1[j];
            float ad = fabsf(d1[j]);
            sum_ad1 += ad;
            if (ad > max_ad1) max_ad1 = ad;
        }
        float mu_d1 = sum_d1 / 63.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mu_d1; var_d1 += d*d; }
        var_d1 /= 63.0f;
        feat[f++] = mu_d1;
        feat[f++] = sqrtf(var_d1 + 1e-6f);
        feat[f++] = max_ad1;
        feat[f++] = sum_ad1 / 63.0f;
        // Second diff
        float d2[62];
        float sum_ad2 = 0, max_ad2 = 0, var_d2 = 0;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            float ad = fabsf(d2[j]);
            sum_ad2 += ad;
            if (ad > max_ad2) max_ad2 = ad;
        }
        float mu_d2 = 0;
        for (int j = 0; j < 62; j++) mu_d2 += d2[j];
        mu_d2 /= 62.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mu_d2; var_d2 += d*d; }
        var_d2 /= 62.0f;
        feat[f++] = sqrtf(var_d2 + 1e-6f);
        feat[f++] = max_ad2;
        feat[f++] = sum_ad2 / 62.0f;
        // Zero-crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[f++] = (float)zc / 62.0f;
        // Autocorrelation at lags 1,2,4,8,16
        int lags[5] = {1,2,4,8,16};
        for (int li = 0; li < 5; li++) {
            int lag = lags[li];
            float ac = 0;
            for (int j = 0; j < 64 - lag; j++) ac += xc[j] * xc[j+lag];
            feat[f++] = ac / (64 - lag);
        }
        // Peak counts at 2,3,4 sigma
        for (int ti = 0; ti < 3; ti++) {
            float th = (ti==0)?2.0f:(ti==1?3.0f:4.0f);
            int pk = 0;
            for (int j = 0; j < 64; j++) if (fabsf(xc[j]) > th) pk++;
            feat[f++] = (float)pk / 64.0f;
        }
        // Level shift: max cumulative sum range
        float cs = 0, cs_min = 0, cs_max = 0;
        for (int j = 0; j < 64; j++) {
            cs += xc[j];
            if (cs < cs_min) cs_min = cs;
            if (cs > cs_max) cs_max = cs;
        }
        feat[f++] = (cs_max - cs_min) / 64.0f;
        // DFT bands (4 bands of 8 bins each)
        float re[32], im[32];
        for (int k = 0; k < 32; k++) {
            float sr = 0, si = 0;
            for (int n = 0; n < 64; n++) {
                sr += xc[n] * cos32[k][n];
                si += xc[n] * sin32[k][n];
            }
            re[k] = sr; im[k] = si;
        }
        for (int band = 0; band < 4; band++) {
            float pwr = 0;
            for (int k = band*8; k < (band+1)*8; k++) {
                pwr += re[k]*re[k] + im[k]*im[k];
            }
            feat[f++] = pwr / 64.0f;
        }
        // Spectral centroid
        float num = 0, den = 0;
        for (int k = 0; k < 32; k++) {
            float pwr = re[k]*re[k] + im[k]*im[k];
            num += pwr * k;
            den += pwr;
        }
        feat[f++] = (den > 1e-6f) ? (num / den) / 32.0f : 0.0f;
        // Spectral flatness
        float log_sum = 0, arith_sum = 0;
        for (int k = 0; k < 32; k++) {
            float pwr = re[k]*re[k] + im[k]*im[k] + 1e-12f;
            log_sum += logf(pwr);
            arith_sum += pwr;
        }
        float geo = expf(log_sum / 32.0f);
        float ari = arith_sum / 32.0f;
        feat[f++] = geo / (ari + 1e-6f);
        // Skewness, kurtosis of xc
        float m3 = 0, m4 = 0;
        for (int j = 0; j < 64; j++) {
            float v = xc[j];
            m3 += v*v*v;
            m4 += v*v*v*v;
        }
        m3 /= 64.0f; m4 /= 64.0f;
        feat[f++] = m3 / (sd*sd*sd + 1e-6f);
        feat[f++] = m4 / (sd*sd*sd*sd + 1e-6f) - 3.0f;
        // Quantiles: sort xf
        for (int j = 0; j < 64; j++) xc[j] = xf[j]; // reuse xc as temp
        sort64(xc);
        feat[f++] = xc[6];   // ~10th percentile
        feat[f++] = xc[57];  // ~90th percentile
        // Verify
        if (f != 32) { fprintf(stderr, "feature count %d != 32\n", f); return 3; }
        // MLP forward
        // Layer 1: 32 -> 32 ReLU
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int j = 0; j < d; j++) sum += feat[j] * W1[(long)j * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }
        // Layer 2: 32 -> 16 ReLU
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int j = 0; j < H1; j++) sum += h1[j] * W2[(long)j * H2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }
        // Output: 16 -> 2
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int j = 0; j < H2; j++) sum += h2[j] * W3[(long)j * C + c];
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```