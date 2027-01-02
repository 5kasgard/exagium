```hypothesis
We propose a family "label-anomfeat" that computes 20 handcrafted time-series features (mean, variance, skew, kurtosis, range, and autocorrelations at lags 1–15) from each 64-sample window, then classifies with a small 1-hidden-layer MLP (16 ReLU units). This captures the temporal structure of anomalies (spikes, level shifts, frequency changes) better than per-byte linear models, while keeping inference fast (~352 FLOPs per item). If dev accuracy does not exceed 0.988, the feature set is insufficient and we would need richer features or a different architecture.
```

```python
"""label-anomfeat: handcrafted time-series features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Model hyperparameters
F = 20          # number of handcrafted features
H = 16          # hidden units (0 for linear)
C = 2           # classes (from card)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x414E4F4D  # 'ANOM' in little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features_batch(X):
    """X: (N, 64) uint8 -> (N, F) float32"""
    N = X.shape[0]
    feats = np.zeros((N, F), dtype=np.float32)
    for n in range(N):
        x = X[n].astype(np.float32)          # 0..255
        mean = x.mean()
        var = ((x - mean) ** 2).mean()
        std = math.sqrt(var + 1e-8)
        # 0: mean
        feats[n, 0] = mean
        # 1: std
        feats[n, 1] = std
        # 2: range
        feats[n, 2] = x.max() - x.min()
        # 3: skewness
        feats[n, 3] = ((x - mean) ** 3).mean() / (std ** 3 + 1e-8)
        # 4: kurtosis (excess)
        feats[n, 4] = ((x - mean) ** 4).mean() / (std ** 4 + 1e-8) - 3.0
        # 5-19: autocorrelations at lags 1..15
        for lag in range(1, 16):
            if lag >= 64:
                ac = 0.0
            else:
                x1 = x[:-lag]
                x2 = x[lag:]
                ac = ((x1 - mean) * (x2 - mean)).mean() / (var + 1e-8)
            feats[n, 4 + lag] = ac
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features
    Z = compute_features_batch(X_bytes)   # (n, F) float32

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0, dtype=np.float32)
                logits = h @ W2 + b2
                g = softmax_grad(logits, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0)
                ]
            else:
                logits = z @ W1 + b1
                g = softmax_grad(logits, yy)
                grads = [
                    z.T @ g + L2 * W1,
                    g.sum(0)
                ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, F, H, C, then W1, b1, (W2, b2 if H>0) all float32 row-major
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Computes 20 handcrafted features per 64-byte window, then runs a small MLP (16 ReLU) or linear classifier. */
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
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 20 || (H != 0 && H != 16)) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * ( (long)F * (H ? H : C) + (H ? H : C) + (H ? (long)H * C + C : 0) );
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)F * (H ? H : C);
    const float *W2 = H ? b1 + (H ? H : C) : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float32 (0..255)
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = (float)xi[j];

        // Compute mean, variance, std
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += f[j];
        mean /= 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = f[j] - mean; var += d * d; }
        var /= 64.0f;
        float std = sqrtf(var + 1e-8f);

        // Skewness and kurtosis
        float skew = 0.0f, kurt = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = f[j] - mean;
            float d3 = d * d * d;
            float d4 = d3 * d;
            skew += d3;
            kurt += d4;
        }
        skew /= 64.0f; kurt /= 64.0f;
        float std3 = std * std * std;
        float std4 = std3 * std;
        skew /= (std3 + 1e-8f);
        kurt = kurt / (std4 + 1e-8f) - 3.0f;

        // Range
        float minv = f[0], maxv = f[0];
        for (int j = 1; j < 64; j++) { if (f[j] < minv) minv = f[j]; if (f[j] > maxv) maxv = f[j]; }
        float range = maxv - minv;

        // Autocorrelations lags 1..15
        float ac[15];
        for (int lag = 1; lag <= 15; lag++) {
            float sum = 0.0f;
            int lim = 64 - lag;
            for (int j = 0; j < lim; j++) sum += (f[j] - mean) * (f[j + lag] - mean);
            ac[lag - 1] = (lim > 0) ? (sum / lim) / (var + 1e-8f) : 0.0f;
        }

        // Pack features
        feat[0] = mean;
        feat[1] = std;
        feat[2] = range;
        feat[3] = skew;
        feat[4] = kurt;
        for (int lag = 0; lag < 15; lag++) feat[5 + lag] = ac[lag];

        // Forward pass
        if (H) {
            // hidden = ReLU(feat @ W1 + b1)
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + u];
                hidden[u] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = feat @ W1 + b1
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * C + c];
                logits[c] = sum;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```