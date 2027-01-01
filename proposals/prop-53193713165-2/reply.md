```hypothesis
Family: label-tsfeat (temporal features + linear head). The anomalies (spike, level shift, frequency change) are temporal patterns poorly captured by per-byte independent features. Hand-crafted time-series features (moments, differences, DCT, autocorrelation) explicitly encode these patterns. A linear head on 24 features should beat per-byte logistic regression at far lower compute (no per-byte tables, ~1.5k ops/item). Failure: dev accuracy <= label-linear.
```
```python
"""label-tsfeat: temporal features + linear head for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (24): mean, std, min, max; diff1 mean/std/maxabs; diff2 mean/std/maxabs;
DCT-II coeffs 0..7; high-freq DCT energy (coeffs 8..31); autocorr lags 1,2,4,8,16.
Linear classifier with Adam (lr=3e-3, L2=1e-4), deterministic seed 1."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # 'TSF1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# Precompute DCT-II basis for 64-point, first 32 coeffs (0..31)
N = 64
K_DCT = 32
dct_basis = np.zeros((K_DCT, N), dtype=np.float32)
for k in range(K_DCT):
    for n in range(N):
        dct_basis[k, n] = math.cos(math.pi * k * (n + 0.5) / N)
    if k == 0:
        dct_basis[k] *= math.sqrt(1.0 / N)
    else:
        dct_basis[k] *= math.sqrt(2.0 / N)

# Autocorrelation lags
AC_LAGS = [1, 2, 4, 8, 16]

def compute_features(X_uint8):
    """X_uint8: (n, 64) uint8 -> (n, 24) float32 features"""
    n = X_uint8.shape[0]
    X = X_uint8.astype(np.float32)  # 0..255
    feats = np.zeros((n, 24), dtype=np.float32)
    for i in range(n):
        x = X[i]
        f = feats[i]
        # 0-3: mean, std, min, max
        f[0] = x.mean()
        f[1] = x.std()
        f[2] = x.min()
        f[3] = x.max()
        # 4-6: diff1 stats
        d1 = np.diff(x)
        f[4] = d1.mean()
        f[5] = d1.std()
        f[6] = np.abs(d1).max()
        # 7-9: diff2 stats
        d2 = np.diff(d1)
        f[7] = d2.mean()
        f[8] = d2.std()
        f[9] = np.abs(d2).max()
        # 10-17: DCT coeffs 0..7
        dct = dct_basis[:8] @ x
        f[10:18] = dct
        # 18: high-freq DCT energy (coeffs 8..31)
        dct_hf = dct_basis[8:] @ x
        f[18] = np.sum(dct_hf * dct_hf)
        # 19-23: autocorrelation at lags
        xc = x - x.mean()
        var = np.dot(xc, xc) + 1e-8
        for li, lag in enumerate(AC_LAGS):
            if lag < N:
                f[19 + li] = np.dot(xc[:-lag], xc[lag:]) / var
            else:
                f[19 + li] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64

    F = compute_features(X)
    # Normalize features on training set
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # Linear head: W[k, C], b[C]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, C; f_mean[F], f_std[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, k, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format: magic(0x54534631), F, C; f_mean[F], f_std[F], W[F*C], b[C] (all float32 LE). */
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

// DCT-II basis for N=64, K=32 (coeffs 0..31), stored as float32[32][64]
// Generated from Python: cos(pi * k * (n + 0.5) / 64) * sqrt(2/64) (k>0) or sqrt(1/64) (k=0)
static const float dct_basis[32][64] = {
#include "dct_basis.inc"
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    float *hdr = (float *)wb;
    // First 3 ints are magic, F, C (packed as int32, but we read as float* after)
    int32_t *ihdr = (int32_t *)wb;
    if (nw < 12 || ihdr[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = ihdr[1], C = ihdr[2];
    if (F != 24 || C != 2) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    // Expect size: 12 + 4*(F + F + F*C + C) = 12 + 4*(24+24+48+2) = 12 + 4*98 = 404
    if (nw != 12 + 4 * (F + F + F * C + C)) { fprintf(stderr, "bad weights size %ld != %d\n", nw, 12 + 4 * (F + F + F * C + C)); return 3; }

    float *f_mean = (float *)(wb + 12);
    float *f_std = f_mean + F;
    float *W = f_std + F;
    float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[24], z[24], logits[2];

    // Precompute DCT basis pointers for first 8 and high-freq (8..31)
    const float *dct_lo[8];
    const float *dct_hi[24];
    for (int k = 0; k < 8; k++) dct_lo[k] = dct_basis[k];
    for (int k = 0; k < 24; k++) dct_hi[k] = dct_basis[8 + k];
    const int ac_lags[5] = {1, 2, 4, 8, 16};

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0-3: mean, std, min, max
        float sum = 0, sum2 = 0, xmin = 255, xmax = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = sqrtf(var > 0 ? var : 0);
        feat[0] = mean; feat[1] = std; feat[2] = xmin; feat[3] = xmax;

        // 4-6: diff1 stats
        float d1[63], sum_d1 = 0, sum2_d1 = 0, maxabs_d1 = 0;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j+1] - xf[j];
            sum_d1 += d1[j];
            sum2_d1 += d1[j] * d1[j];
            float ad = fabsf(d1[j]);
            if (ad > maxabs_d1) maxabs_d1 = ad;
        }
        feat[4] = sum_d1 / 63.0f;
        float var_d1 = sum2_d1 / 63.0f - feat[4] * feat[4];
        feat[5] = sqrtf(var_d1 > 0 ? var_d1 : 0);
        feat[6] = maxabs_d1;

        // 7-9: diff2 stats
        float d2[62], sum_d2 = 0, sum2_d2 = 0, maxabs_d2 = 0;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            sum_d2 += d2[j];
            sum2_d2 += d2[j] * d2[j];
            float ad = fabsf(d2[j]);
            if (ad > maxabs_d2) maxabs_d2 = ad;
        }
        feat[7] = sum_d2 / 62.0f;
        float var_d2 = sum2_d2 / 62.0f - feat[7] * feat[7];
        feat[8] = sqrtf(var_d2 > 0 ? var_d2 : 0);
        feat[9] = maxabs_d2;

        // 10-17: DCT coeffs 0..7
        for (int c = 0; c < 8; c++) {
            float acc = 0;
            const float *basis = dct_lo[c];
            for (int j = 0; j < 64; j++) acc += basis[j] * xf[j];
            feat[10 + c] = acc;
        }

        // 18: high-freq DCT energy (coeffs 8..31)
        float hf_energy = 0;
        for (int c = 0; c < 24; c++) {
            float acc = 0;
            const float *basis = dct_hi[c];
            for (int j = 0; j < 64; j++) acc += basis[j] * xf[j];
            hf_energy += acc * acc;
        }
        feat[18] = hf_energy;

        // 19-23: autocorrelation at lags 1,2,4,8,16
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;
        float var_x = 0;
        for (int j = 0; j < 64; j++) var_x += xc[j] * xc[j];
        var_x += 1e-8f;
        for (int li = 0; li < 5; li++) {
            int lag = ac_lags[li];
            float acc = 0;
            for (int j = 0; j < 64 - lag; j++) acc += xc[j] * xc[j + lag];
            feat[19 + li] = acc / var_x;
        }

        // Normalize
        for (int j = 0; j < F; j++) {
            z[j] = (feat[j] - f_mean[j]) / f_std[j];
        }

        // Linear logits
        for (int c = 0; c < C; c++) {
            float acc = b[c];
            for (int j = 0; j < F; j++) acc += z[j] * W[j * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```