```hypothesis
Family: featmlp2 (handcrafted time-series features + small MLP).
Why: The anomaly signal is a 64-sample sinusoid with three anomaly types (spike, level shift, frequency change). A linear model on raw bytes cannot capture temporal structure efficiently. Handcrafted features (mean, std, differences, autocorrelation, peak stats) directly target these anomalies, and a tiny 1-hidden-layer MLP (16 units) on 20 features adds nonlinearity with minimal compute. This should beat label-linear (0.9695) and approach featlog (0.9795) at lower cost than CNN/MLP on raw bytes.
Failure signal: If dev accuracy ≤ 0.970 or instructions/item > 10000, the feature set or MLP is insufficient.
```

```python
"""featmlp2: handcrafted features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, feat_dim, hidden_dim, n_classes; float32 feat_mean[feat_dim], feat_std[feat_dim],
         W1[feat_dim,hidden], b1[hidden], W2[hidden,n_classes], b2[n_classes]."""
import json, math, struct, sys

import numpy as np

FEAT_DIM = 20
HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D4C50  # 'FMLP'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(x):  # x: (64,) float32
    # Basic stats
    mean = x.mean()
    std = x.std() + 1e-6
    mn = x.min()
    mx = x.max()
    rng = mx - mn
    # First differences
    d1 = x[1:] - x[:-1]  # 63
    mean_d1 = d1.mean()
    std_d1 = d1.std() + 1e-6
    max_abs_d1 = np.abs(d1).max()
    # Second differences
    d2 = d1[1:] - d1[:-1]  # 62
    mean_d2 = d2.mean()
    std_d2 = d2.std() + 1e-6
    max_abs_d2 = np.abs(d2).max()
    # Zero crossings of d1
    zc = ((d1[:-1] * d1[1:]) < 0).sum()
    # Energy and abs sum
    energy = (x * x).sum()
    abs_sum = np.abs(x).sum()
    # Skewness and kurtosis
    z = (x - mean) / std
    skew = (z ** 3).mean()
    kurt = (z ** 4).mean() - 3.0
    # Autocorrelation lags 1,2,3
    acf = []
    for lag in (1, 2, 3):
        if lag < len(x):
            num = (x[:-lag] - mean) * (x[lag:] - mean)
            den = ((x - mean) ** 2).sum()
            acf.append(num.sum() / den if den > 0 else 0.0)
        else:
            acf.append(0.0)
    # Peak count (local maxima)
    peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
    feats = np.array([
        mean, std, mn, mx, rng,
        mean_d1, std_d1, max_abs_d1,
        mean_d2, std_d2, max_abs_d2,
        float(zc), energy, abs_sum,
        skew, kurt,
        acf[0], acf[1], acf[2],
        float(peaks)
    ], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # Compute features
    X = np.zeros((n, FEAT_DIM), dtype=np.float32)
    for i in range(n):
        X[i] = compute_features(dequantize(X_bytes[i]))
    # Normalize features
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0) + 1e-6
    Z = (X - feat_mean) / feat_std
    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (FEAT_DIM, HIDDEN)) * math.sqrt(6.0 / FEAT_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backprop
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights
    out = struct.pack("<5i", MAGIC, FEAT_DIM, HIDDEN, C, 0)  # last 0 reserved
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* featmlp2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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

/* compute 20 features from 64-byte window (dequantized to float) */
static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    /* basic stats */
    float mean = 0.0f, mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) { mean += x[i]; if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f) + 1e-6f;
    float rng = mx - mn;

    /* first differences */
    float d1[63];
    float mean_d1 = 0.0f, max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i+1] - x[i];
        mean_d1 += d1[i];
        float ad = fabsf(d1[i]); if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    mean_d1 /= 63.0f;
    float var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - mean_d1; var_d1 += d * d; }
    float std_d1 = sqrtf(var_d1 / 63.0f) + 1e-6f;

    /* second differences */
    float d2[62];
    float mean_d2 = 0.0f, max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        mean_d2 += d2[i];
        float ad = fabsf(d2[i]); if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    mean_d2 /= 62.0f;
    float var_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - mean_d2; var_d2 += d * d; }
    float std_d2 = sqrtf(var_d2 / 62.0f) + 1e-6f;

    /* zero crossings of d1 */
    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0.0f) zc++;

    /* energy and abs sum */
    float energy = 0.0f, abs_sum = 0.0f;
    for (int i = 0; i < 64; i++) { energy += x[i] * x[i]; abs_sum += fabsf(x[i]); }

    /* skewness and kurtosis */
    float skew = 0.0f, kurt = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = (x[i] - mean) / std;
        float z3 = z * z * z;
        float z4 = z3 * z;
        skew += z3; kurt += z4;
    }
    skew /= 64.0f; kurt = kurt / 64.0f - 3.0f;

    /* autocorrelation lags 1,2,3 */
    float acf[3] = {0};
    for (int lag = 1; lag <= 3; lag++) {
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 64 - lag; i++) {
            float xi = x[i] - mean;
            num += xi * (x[i+lag] - mean);
            den += xi * xi;
        }
        acf[lag-1] = (den > 0.0f) ? num / den : 0.0f;
    }

    /* peak count */
    int peaks = 0;
    for (int i = 1; i < 63; i++) if (x[i] > x[i-1] && x[i] > x[i+1]) peaks++;

    /* pack features */
    feat[0] = mean; feat[1] = std; feat[2] = mn; feat[3] = mx; feat[4] = rng;
    feat[5] = mean_d1; feat[6] = std_d1; feat[7] = max_abs_d1;
    feat[8] = mean_d2; feat[9] = std_d2; feat[10] = max_abs_d2;
    feat[11] = (float)zc; feat[12] = energy; feat[13] = abs_sum;
    feat[14] = skew; feat[15] = kurt;
    feat[16] = acf[0]; feat[17] = acf[1]; feat[18] = acf[2];
    feat[19] = (float)peaks;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x464D4C50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int feat_dim = hd[1], hidden = hd[2], C = hd[3];
    if (feat_dim != 20 || hidden != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L*feat_dim + 4L*feat_dim + 4L*feat_dim*hidden + 4L*hidden + 4L*hidden*C + 4L*C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *feat_mean = ptr; ptr += feat_dim;
    const float *feat_std  = ptr; ptr += feat_dim;
    const float *W1 = ptr; ptr += feat_dim * hidden;
    const float *b1 = ptr; ptr += hidden;
    const float *W2 = ptr; ptr += hidden * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], hidden_arr[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        /* normalize */
        for (int j = 0; j < 20; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        /* hidden layer */
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 20; j++) sum += feat[j] * W1[j * 16 + h];
            hidden_arr[h] = sum > 0.0f ? sum : 0.0f; /* ReLU */
        }
        /* output layer */
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden_arr[h] * W2[h * 2 + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```