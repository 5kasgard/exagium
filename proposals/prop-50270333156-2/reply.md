```hypothesis
Family: label-anomfeat (feature-based logistic regression on 22 handcrafted features).
Why: The anomalies (spike, level shift, frequency change) have distinct signatures in statistics, differences, low-frequency DFT magnitudes, and autocorrelations. A linear model on these 22 features captures them better than raw-byte linear regression, while feature extraction is O(64) and the C inference stays tiny and fast.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or instructions/item > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
F = 22  # number of features
C = 2   # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def byte_to_float(b):
    # (x+4)/8*255 rounded and clipped to 0..255  ->  x = b/255*8 - 4
    return (b.astype(np.float32) * (8.0/255.0) - 4.0)

def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    X = byte_to_float(X_bytes)  # (n, 64) float32
    feats = np.zeros((n, F), dtype=np.float32)
    # Precompute DFT basis for k=1..8
    n_samp = 64
    k_vals = np.arange(1, 9, dtype=np.float32)
    t = np.arange(n_samp, dtype=np.float32)
    cos_basis = np.cos(2*np.pi * np.outer(k_vals, t) / n_samp)  # (8, 64)
    sin_basis = np.sin(2*np.pi * np.outer(k_vals, t) / n_samp)  # (8, 64)
    for i in range(n):
        x = X[i]
        f_idx = 0
        # 1. mean
        mean = x.mean()
        feats[i, f_idx] = mean; f_idx += 1
        # 2. std
        std = x.std()
        feats[i, f_idx] = std; f_idx += 1
        # 3. min, max
        feats[i, f_idx] = x.min(); f_idx += 1
        feats[i, f_idx] = x.max(); f_idx += 1
        # 4. first diff stats (63 values)
        d1 = x[1:] - x[:-1]
        feats[i, f_idx] = d1.mean(); f_idx += 1
        feats[i, f_idx] = d1.std(); f_idx += 1
        feats[i, f_idx] = np.abs(d1).max(); f_idx += 1
        # 5. second diff stats (62 values)
        d2 = d1[1:] - d1[:-1]
        feats[i, f_idx] = d2.mean(); f_idx += 1
        feats[i, f_idx] = d2.std(); f_idx += 1
        feats[i, f_idx] = np.abs(d2).max(); f_idx += 1
        # 6. DFT magnitudes k=1..8
        x_centered = x - mean
        real = cos_basis @ x_centered
        imag = sin_basis @ x_centered
        mag = np.sqrt(real*real + imag*imag)
        feats[i, f_idx:f_idx+8] = mag
        f_idx += 8
        # 7. Autocorrelation at lags 1,2,4,8
        var = np.sum(x_centered * x_centered)
        if var > 1e-12:
            for lag in (1, 2, 4, 8):
                acf = np.sum(x_centered[:-lag] * x_centered[lag:]) / var
                feats[i, f_idx] = acf
                f_idx += 1
        else:
            f_idx += 4
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Extract features
    Z = extract_features(X_bytes)
    # Standardize features on training set
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std < 1e-6] = 1.0
    Z = (Z - f_mean) / f_std
    # Logistic regression (linear, no hidden layer)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Pack weights: magic, F, C, f_mean[F], f_std[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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

#define F 22
#define N_SAMP 64
#define K_DFT 8

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], c = hd[2];
    if (f != F || c != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (2L*F + (long)F*c + c);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + F;
    const float *W      = f_std  + F;
    const float *b      = W      + (long)F * c;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute DFT basis
    float cos_basis[K_DFT][N_SAMP], sin_basis[K_DFT][N_SAMP];
    for (int k = 0; k < K_DFT; k++) {
        float kk = k + 1.0f;
        for (int t = 0; t < N_SAMP; t++) {
            float angle = 2.0f * M_PI * kk * t / N_SAMP;
            cos_basis[k][t] = cosf(angle);
            sin_basis[k][t] = sinf(angle);
        }
    }

    float feat[F];
    float xf[N_SAMP];
    float x_centered[N_SAMP];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N_SAMP) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N_SAMP); return 3; }
        // Convert bytes to float
        for (int j = 0; j < N_SAMP; j++) {
            xf[j] = xi[j] * (8.0f/255.0f) - 4.0f;
        }
        // 1. mean
        float mean = 0.0f;
        for (int j = 0; j < N_SAMP; j++) mean += xf[j];
        mean /= N_SAMP;
        // 2. std, min, max
        float var = 0.0f, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < N_SAMP; j++) {
            float d = xf[j] - mean;
            var += d * d;
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
            x_centered[j] = d;
        }
        float std = sqrtf(var / N_SAMP);
        int fi = 0;
        feat[fi++] = mean;
        feat[fi++] = std;
        feat[fi++] = minv;
        feat[fi++] = maxv;
        // 3. first diff
        float d1_sum = 0.0f, d1_sq = 0.0f, d1_maxabs = 0.0f;
        float d1[63];
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            d1_sum += d1[j];
            d1_sq  += d1[j] * d1[j];
            float ad = fabsf(d1[j]); if (ad > d1_maxabs) d1_maxabs = ad;
        }
        float d1_mean = d1_sum / 63.0f;
        float d1_std = sqrtf(d1_sq/63.0f - d1_mean*d1_mean);
        feat[fi++] = d1_mean;
        feat[fi++] = d1_std;
        feat[fi++] = d1_maxabs;
        // 4. second diff
        float d2_sum = 0.0f, d2_sq = 0.0f, d2_maxabs = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d2 = d1[j+1] - d1[j];
            d2_sum += d2;
            d2_sq  += d2 * d2;
            float ad = fabsf(d2); if (ad > d2_maxabs) d2_maxabs = ad;
        }
        float d2_mean = d2_sum / 62.0f;
        float d2_std = sqrtf(d2_sq/62.0f - d2_mean*d2_mean);
        feat[fi++] = d2_mean;
        feat[fi++] = d2_std;
        feat[fi++] = d2_maxabs;
        // 5. DFT magnitudes k=1..8
        for (int kk = 0; kk < K_DFT; kk++) {
            float real = 0.0f, imag = 0.0f;
            for (int j = 0; j < N_SAMP; j++) {
                real += x_centered[j] * cos_basis[kk][j];
                imag += x_centered[j] * sin_basis[kk][j];
            }
            feat[fi++] = sqrtf(real*real + imag*imag);
        }
        // 6. Autocorrelation lags 1,2,4,8
        if (var > 1e-12f) {
            int lags[4] = {1,2,4,8};
            for (int li = 0; li < 4; li++) {
                int lag = lags[li];
                float acf = 0.0f;
                for (int j = 0; j < N_SAMP - lag; j++) acf += x_centered[j] * x_centered[j+lag];
                feat[fi++] = acf / var;
            }
        } else {
            feat[fi++] = 0.0f;
            feat[fi++] = 0.0f;
            feat[fi++] = 0.0f;
            feat[fi++] = 0.0f;
        }
        // Standardize and classify
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < F; j++) {
            logits[0] += feat[j] * W[j*2 + 0];
            logits[1] += feat[j] * W[j*2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```