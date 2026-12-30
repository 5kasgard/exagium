```hypothesis
Family: anomfeatlog (anomaly feature-based logistic/MLP). Compute 10 handcrafted features per 64-sample window (mean, std, max, min, range, mean absolute diff, outlier count, lag-1 autocorrelation, high-frequency energy, skewness) then train a small MLP (16 hidden ReLU units) with Adam. Features capture spike, level shift, and frequency change anomalies. Should beat label-linear (0.9695) by using domain-specific features; if dev accuracy < 0.97, the feature set is insufficient.
```

```python
"""anomfeatlog: feature-based MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: 10 statistics per 64-byte window. MLP: 16 ReLU hidden units.
Weights format: magic 0x414E4F4D, F, H, C; float32 feature_mean[F], feature_std[F],
W1[F*H], b1[H], W2[H*C], b2[C] (all row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 16  # hidden units
F = 10  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        mean = xi.mean()
        std = xi.std() + 1e-8
        mx = xi.max()
        mn = xi.min()
        rng = mx - mn
        diff = np.abs(xi[1:] - xi[:-1])
        mean_abs_diff = diff.mean()
        outlier = np.sum(np.abs(xi - mean) > 3 * std)
        # autocorrelation lag 1
        x_shift = xi[:-1]
        x_next = xi[1:]
        autocorr = np.sum(x_shift * x_next) / (np.sum(xi * xi) + 1e-8)
        # high frequency energy (mean squared diff)
        hf_energy = np.mean(diff * diff)
        # skewness
        skew = np.mean(((xi - mean) / std) ** 3)
        feat[i] = [mean, std, mx, mn, rng, mean_abs_diff, outlier, autocorr, hf_energy, skew]
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    Z = compute_features(X_bytes)  # (n, F)
    n = Z.shape[0]

    # Standardize features using training set statistics
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32) + 1e-8
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Init weights
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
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
    magic = 0x414E4F4D  # "ANOM"
    out = struct.pack("<4i", magic, F, H, C)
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
/* anomfeatlog infer: ./infer weights.bin in.rec N
 * Computes 10 features per 64-byte window, standardizes, runs MLP (16 ReLU hidden).
 * Output: one byte per record (class index 0 or 1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 10 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *feat_mean = ptr; ptr += F;
    float *feat_std  = ptr; ptr += F;
    float *W1 = ptr; ptr += F * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * C;
    float *b2 = ptr; ptr += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float hidden[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features from 64 bytes
        float sum = 0, sum_sq = 0;
        float mx = -1e9, mn = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum_sq += v * v;
            if (v > mx) mx = v;
            if (v < mn) mn = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum_sq / 64.0f - mean * mean) + 1e-8f;
        float rng = mx - mn;

        float mean_abs_diff = 0, autocorr_num = 0, autocorr_den = 0, hf_energy = 0;
        for (int j = 1; j < 64; j++) {
            float d = xi[j] - xi[j-1];
            float ad = fabsf(d);
            mean_abs_diff += ad;
            hf_energy += d * d;
            autocorr_num += xi[j-1] * xi[j];
            autocorr_den += xi[j-1] * xi[j-1];
        }
        mean_abs_diff /= 63.0f;
        hf_energy /= 63.0f;
        float autocorr = autocorr_num / (autocorr_den + 1e-8f);

        // outlier count
        int outlier = 0;
        float threshold = 3.0f * std;
        for (int j = 0; j < 64; j++) {
            if (fabsf(xi[j] - mean) > threshold) outlier++;
        }

        // skewness
        float skew_sum = 0;
        for (int j = 0; j < 64; j++) {
            float z = (xi[j] - mean) / std;
            skew_sum += z * z * z;
        }
        float skew = skew_sum / 64.0f;

        // Assemble feature vector
        float raw_feat[10] = {mean, std, mx, mn, rng, mean_abs_diff, (float)outlier, autocorr, hf_energy, skew};
        for (int f = 0; f < F; f++) {
            feat[f] = (raw_feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Forward pass: hidden layer
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[f * H + h];
            hidden[h] = acc > 0 ? acc : 0.0f; // ReLU
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```