```hypothesis
Family: temporal-feat (handcrafted temporal features + small MLP). The 64-sample quantized sinusoids carry anomalies (spikes, level shifts, frequency changes) that manifest in derivatives, spectral content, and distribution statistics. Extracting 32 robust features (differences, autocorr, FFT magnitudes, quantiles) then classifying with a 32→16→2 MLP should beat label-linear's per-byte logistic regression on dev accuracy while staying under ~10k instructions/item. Failure: dev accuracy ≤ label-linear or instructions > 15k.
```
```python
import json, math, struct, sys

import numpy as np

H1, H2 = 32, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, 32) float32 features."""
    n = X.shape[0]
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # inverse quantize approx
    feats = []
    
    # 1. Basic stats (4)
    feats.append(x.mean(axis=1, keepdims=True))
    feats.append(x.std(axis=1, keepdims=True))
    feats.append(x.max(axis=1, keepdims=True) - x.min(axis=1, keepdims=True))
    feats.append(np.median(x, axis=1, keepdims=True))
    
    # 2. First differences - spike detection (8)
    dx = np.diff(x, axis=1)
    feats.append(dx.mean(axis=1, keepdims=True))
    feats.append(dx.std(axis=1, keepdims=True))
    feats.append(np.max(np.abs(dx), axis=1, keepdims=True))
    feats.append(np.sum(np.abs(dx) > 3.0, axis=1, keepdimsTrue=True) / 63.0)  # spike count rate
    feats.append(np.percentile(dx, 99, axis=1, keepdims=True))
    feats.append(np.percentile(dx, 1, axis=1, keepdims=True))
    feats.append((dx ** 2).mean(axis=1, keepdims=True))
    feats.append((dx ** 3).mean(axis=1, keepdims=True))  # skewness proxy
    
    # 3. Second differences - frequency change detection (6)
    d2x = np.diff(dx, axis=1)
    feats.append(d2x.mean(axis=1, keepdims=True))
    feats.append(d2x.std(axis=1, keepdims=True))
    feats.append(np.max(np.abs(d2x), axis=1, keepdims=True))
    feats.append(np.sum(np.abs(d2x) > 2.0, axis=1, keepdims=True) / 62.0)
    feats.append((d2x ** 2).mean(axis=1, keepdims=True))
    feats.append((np.diff(d2x, axis=1) ** 2).mean(axis=1, keepdims=True))  # 3rd diff energy
    
    # 4. Autocorrelation at lags 1,2,4,8,16 (5)
    for lag in [1, 2, 4, 8, 16]:
        if lag < 64:
            corr = np.mean(x[:, :-lag] * x[:, lag:], axis=1, keepdims=True)
            feats.append(corr)
    
    # 5. FFT magnitudes at key bins (8) - detect frequency changes
    # Use 64-point DFT magnitudes at bins 1,2,3,4,5,6,7,8 (fundamental + harmonics)
    # Real FFT: bins 0..32, we take 1..8 (skip DC)
    for k in range(1, 9):
        # DFT bin k: sum x[n] * exp(-2j*pi*k*n/64)
        n_arr = np.arange(64, dtype=np.float32)
        cos_k = np.cos(2 * np.pi * k * n_arr / 64)
        sin_k = np.sin(2 * np.pi * k * n_arr / 64)
        real_part = np.dot(x, cos_k) / 32.0
        imag_part = np.dot(x, sin_k) / 32.0
        mag = np.sqrt(real_part ** 2 + imag_part ** 2)
        feats.append(mag.reshape(-1, 1))
    
    # 6. Quantile spread (1) - robust level shift detection
    q75 = np.percentile(x, 75, axis=1, keepdims=True)
    q25 = np.percentile(x, 25, axis=1, keepdims=True)
    feats.append(q75 - q25)
    
    F = np.concatenate(feats, axis=1).astype(np.float32)
    assert F.shape[1] == 32, f"Expected 32 features, got {F.shape[1]}"
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    
    # Extract features
    Z = extract_features(X)
    n, d = Z.shape
    assert d == 32
    
    # Standardize features using training statistics
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    
    rng = np.random.default_rng(SEED)
    
    # MLP: 32 -> H1 -> H2 -> 2
    W1 = (rng.uniform(-1, 1, (d, H1)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    
    params = [W1, b1, W2, b2, W3, b3]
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
            
            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            
            # Backward
            g3 = softmax_grad(logits, yy)
            gh2 = (g3 @ W3.T) * (a2 > 0)
            g2 = h1.T @ gh2 + L2 * W2
            b2_grad = gh2.sum(0)
            gh1 = (gh2 @ W2.T) * (a1 > 0)
            g1 = z.T @ gh1 + L2 * W1
            b1_grad = gh1.sum(0)
            g3_W = h2.T @ g3 + L2 * W3
            b3_grad = g3.sum(0)
            
            grads = [g1, b1_grad, g2, b2_grad, g3_W, b3_grad]
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Export: magic, d, H1, H2, C; then feature stats (mu, sd), then weights
    # Feature stats: 2 * d float32
    # Weights: W1[d,H1], b1[H1], W2[H1,H2], b2[H2], W3[H2,C], b3[C]
    magic = 0x54454D50  # "TEMP"
    out = struct.pack("<5i", magic, d, H1, H2, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    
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

#define MAX(x,y) ((x)>(y)?(x):(y))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 32 || C != 2 || H1 != 32 || H2 != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    
    long expected = 20 + 4L * (2L*d + d*H1 + H1 + H1*H2 + H2 + H2*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + (long)d * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);
    
    // Precompute DFT basis for FFT features (bins 1..8)
    float cos_basis[8][64];
    float sin_basis[8][64];
    for (int k = 1; k <= 8; k++) {
        for (int n = 0; n < 64; n++) {
            float ang = 2.0f * M_PI * k * n / 64.0f;
            cos_basis[k-1][n] = cosf(ang);
            sin_basis[k-1][n] = sinf(ang);
        }
    }
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        // Dequantize to float approx [-4, 4]
        float xf[64];
        for (int j = 0; j < 64; j++) {
            xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        }
        
        // 1. Basic stats (4)
        float sum = 0, sum2 = 0, xmax = -1e9, xmin = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v;
            sum2 += v * v;
            if (v > xmax) xmax = v;
            if (v < xmin) xmin = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(MAX(variance, 0));
        feat[0] = mean;
        feat[1] = std;
        feat[2] = xmax - xmin;
        // median - approximate with nth_element style (just use mean for speed, or compute properly)
        // For speed, we'll compute median by sorting a copy
        float sorted[64];
        memcpy(sorted, xf, 64 * sizeof(float));
        for (int a = 0; a < 63; a++) {
            for (int b = a + 1; b < 64; b++) {
                if (sorted[a] > sorted[b]) { float t = sorted[a]; sorted[a] = sorted[b]; sorted[b] = t; }
            }
        }
        feat[3] = (sorted[31] + sorted[32]) * 0.5f;
        
        // 2. First differences (8)
        float dx[63];
        float dx_sum = 0, dx_sum2 = 0, dx_maxabs = 0, dx_spike_cnt = 0;
        float dx_sum3 = 0;
        for (int j = 0; j < 63; j++) {
            float v = xf[j+1] - xf[j];
            dx[j] = v;
            dx_sum += v;
            dx_sum2 += v * v;
            float av = fabsf(v);
            if (av > dx_maxabs) dx_maxabs = av;
            if (av > 3.0f) dx_spike_cnt += 1;
            dx_sum3 += v * v * v;
        }
        feat[4] = dx_sum / 63.0f;
        feat[5] = sqrtf(MAX(dx_sum2 / 63.0f - feat[4]*feat[4], 0));
        feat[6] = dx_maxabs;
        feat[7] = dx_spike_cnt / 63.0f;
        // percentiles 99 and 1 of dx - approximate with max/min of sorted
        float dx_sorted[63];
        memcpy(dx_sorted, dx, 63 * sizeof(float));
        for (int a = 0; a < 62; a++) {
            for (int b = a + 1; b < 63; b++) {
                if (dx_sorted[a] > dx_sorted[b]) { float t = dx_sorted[a]; dx_sorted[a] = dx_sorted[b]; dx_sorted[b] = t; }
            }
        }
        feat[8] = dx_sorted[61]; // ~99th percentile
        feat[9] = dx_sorted[0];  // ~1st percentile
        feat[10] = dx_sum2 / 63.0f;
        feat[11] = dx_sum3 / 63.0f;
        
        // 3. Second differences (6)
        float d2x[62];
        float d2x_sum = 0, d2x_sum2 = 0, d2x_maxabs = 0, d2x_spike_cnt = 0;
        for (int j = 0; j < 62; j++) {
            float v = dx[j+1] - dx[j];
            d2x[j] = v;
            d2x_sum += v;
            d2x_sum2 += v * v;
            float av = fabsf(v);
            if (av > d2x_maxabs) d2x_maxabs = av;
            if (av > 2.0f) d2x_spike_cnt += 1;
        }
        feat[12] = d2x_sum / 62.0f;
        feat[13] = sqrtf(MAX(d2x_sum2 / 62.0f - feat[12]*feat[12], 0));
        feat[14] = d2x_maxabs;
        feat[15] = d2x_spike_cnt / 62.0f;
        feat[16] = d2x_sum2 / 62.0f;
        
        // 3rd diff energy
        float d3x_sum2 = 0;
        for (int j = 0; j < 61; j++) {
            float v = d2x[j+1] - d2x[j];
            d3x_sum2 += v * v;
        }
        feat[17] = d3x_sum2 / 61.0f;
        
        // 4. Autocorrelation at lags 1,2,4,8,16 (5)
        for (int li = 0; li < 5; li++) {
            int lag = (li==0?1:li==1?2:li==2?4:li==3?8:16);
            float corr = 0;
            int cnt = 64 - lag;
            for (int j = 0; j < cnt; j++) {
                corr += xf[j] * xf[j + lag];
            }
            feat[18 + li] = corr / cnt;
        }
        
        // 5. FFT magnitudes bins 1..8 (8)
        for (int k = 1; k <= 8; k++) {
            float real = 0, imag = 0;
            for (int n = 0; n < 64; n++) {
                real += xf[n] * cos_basis[k-1][n];
                imag += xf[n] * sin_basis[k-1][n];
            }
            real /= 32.0f;
            imag /= 32.0f;
            feat[23 + (k-1)] = sqrtf(real*real + imag*imag);
        }
        
        // 6. Quantile spread (1) - IQR
        feat[31] = sorted[47] - sorted[15]; // 75th - 25th percentile
        
        // Standardize features
        for (int j = 0; j < d; j++) {
            feat[j] = (feat[j] - mu[j]) / sd[j];
        }
        
        // MLP forward: 32 -> H1(32) ReLU -> H2(16) ReLU -> C(2)
        for (int u = 0; u < H1; u++) {
            float acc = b1[u];
            for (int j = 0; j < d; j++) {
                acc += feat[j] * W1[(long)j * H1 + u];
            }
            h1[u] = acc > 0 ? acc : 0;
        }
        for (int v = 0; v < H2; v++) {
            float acc = b2[v];
            for (int u = 0; u < H1; u++) {
                acc += h1[u] * W2[(long)u * H2 + v];
            }
            h2[v] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b3[c];
            for (int v = 0; v < H2; v++) {
                acc += h2[v] * W3[(long)v * C + c];
            }
            logits[c] = acc;
        }
        
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```