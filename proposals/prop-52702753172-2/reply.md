```hypothesis
The stat-mlp family computes 10 handcrafted statistical features per 64-sample window (mean, std, min, max, range, mean absolute first/second differences, lag-1 autocorrelation, sum of squared first differences, max absolute first difference) and feeds them into a small one-hidden-layer MLP (16 ReLU units). These features directly target the three anomaly types: level shifts affect mean/range, spikes affect max/min/differences, and frequency changes affect autocorrelation and difference statistics. The low-dimensional feature space reduces noise and allows a tiny MLP to achieve higher accuracy than a linear model on raw bytes, while inference remains extremely fast (O(64) feature extraction + small MLP). If dev accuracy does not beat label-linear, it suggests the anomalies are not well captured by these statistics or the MLP overfits the small training set.
```

```python
"""stat-mlp: statistical features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
H = 16               # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x53544D4C   # "STML"
F = 10               # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (N, 64) uint8 -> (N, F) float32
    N = X.shape[0]
    x = X.astype(np.float32)   # 0..255
    feats = np.zeros((N, F), dtype=np.float32)
    # f0: mean
    feats[:, 0] = x.mean(axis=1)
    # f1: std
    feats[:, 1] = x.std(axis=1)
    # f2: max
    feats[:, 2] = x.max(axis=1)
    # f3: min
    feats[:, 3] = x.min(axis=1)
    # f4: range
    feats[:, 4] = feats[:, 2] - feats[:, 3]
    # first differences
    diff1 = x[:, 1:] - x[:, :-1]          # (N, 63)
    abs_diff1 = np.abs(diff1)
    # f5: mean absolute first diff
    feats[:, 5] = abs_diff1.mean(axis=1)
    # f9: max absolute first diff
    feats[:, 9] = abs_diff1.max(axis=1)
    # f8: sum of squared first diff (energy of high freq)
    feats[:, 8] = (diff1 * diff1).sum(axis=1)
    # second differences
    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]   # (N, 62)
    # f6: mean absolute second diff
    feats[:, 6] = np.abs(diff2).mean(axis=1)
    # f7: autocorrelation at lag 1
    x_centered = x - feats[:, 0:1]
    num = (x_centered[:, :-1] * x_centered[:, 1:]).sum(axis=1)
    den = (x_centered * x_centered).sum(axis=1)
    feats[:, 7] = np.where(den > 0, num / den, 0.0)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    Z = compute_features(X_bytes)   # (N, F) float32
    n, f = Z.shape
    assert f == F

    # Standardize features using training data
    mean = Z.mean(axis=0).astype(np.float32)
    std = Z.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # Initialize MLP weights
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0   # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, F, H, C, mean[F], std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* stat-mlp inference: ./infer weights.bin in.rec N
 * Computes 10 statistical features per 64-byte window, normalizes, runs a 1-hidden-layer MLP (16 ReLU units). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 10 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (2*F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + F;
    const float *W1   = std + F;
    const float *b1   = W1 + (long)F * H;
    const float *W2   = b1 + H;
    const float *b2   = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float samples[64];
        for (int j = 0; j < 64; j++) samples[j] = (float)xi[j];

        // Compute features
        // f0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += samples[j];
        float mean_val = sum / 64.0f;
        feat[0] = mean_val;

        // f1: std, f2: max, f3: min
        float var = 0.0f;
        float max_val = samples[0], min_val = samples[0];
        for (int j = 0; j < 64; j++) {
            float d = samples[j] - mean_val;
            var += d * d;
            if (samples[j] > max_val) max_val = samples[j];
            if (samples[j] < min_val) min_val = samples[j];
        }
        feat[1] = sqrtf(var / 64.0f);
        feat[2] = max_val;
        feat[3] = min_val;
        feat[4] = max_val - min_val; // range

        // first differences
        float sum_abs_diff1 = 0.0f;
        float max_abs_diff1 = 0.0f;
        float sum_sq_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = samples[j+1] - samples[j];
            float ad = fabsf(d);
            sum_abs_diff1 += ad;
            sum_sq_diff1 += d * d;
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
        }
        feat[5] = sum_abs_diff1 / 63.0f;      // mean abs diff1
        feat[9] = max_abs_diff1;              // max abs diff1
        feat[8] = sum_sq_diff1;               // sum sq diff1

        // second differences
        float sum_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = samples[j+2] - 2.0f * samples[j+1] + samples[j];
            sum_abs_diff2 += fabsf(d);
        }
        feat[6] = sum_abs_diff2 / 62.0f;      // mean abs diff2

        // autocorrelation lag 1
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d1 = samples[j] - mean_val;
            float d2 = samples[j+1] - mean_val;
            num += d1 * d2;
            den += d1 * d1;
        }
        feat[7] = (den > 0.0f) ? num / den : 0.0f;

        // Normalize features
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - mean[j]) / std[j];
        }

        // MLP forward: hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < F; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // Output logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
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