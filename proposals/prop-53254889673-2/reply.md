```hypothesis
Family: featlin (linear model on handcrafted anomaly features).
Why: The anomaly types (spike, level shift, frequency change) produce distinct signatures in differences, local statistics, and autocorrelation. A linear model on 204 engineered features (differences, autocorrelations, window statistics) captures these signatures with minimal compute. The features are zero‑mean or globally normalized, so a simple logistic regression trains fast and generalizes well.
Failure signal: If dev accuracy ≤ 0.9795 (current featlog best) or inference cost exceeds 10k instructions/item, the feature set is not pulling its weight.
```

```python
"""featlin: linear anomaly detector on handcrafted features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # 'FEAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(window: np.ndarray) -> np.ndarray:
    """window: uint8[64] -> float32[204]"""
    x = window.astype(np.float32)
    feats = []
    # 1-63: first differences
    d1 = x[1:] - x[:-1]
    feats.append(d1)
    # 64-125: second differences
    d2 = d1[1:] - d1[:-1]
    feats.append(d2)
    # 126-188: absolute first differences
    feats.append(np.abs(d1))
    # 189-196: autocorrelation lags 1..8 (dot products)
    ac = []
    for lag in range(1, 9):
        ac.append(np.sum(x[:64-lag] * x[lag:]))
    feats.append(np.array(ac, dtype=np.float32))
    # 197: mean of |d1|
    feats.append(np.array([np.mean(np.abs(d1))], dtype=np.float32))
    # 198: max of |d1|
    feats.append(np.array([np.max(np.abs(d1))], dtype=np.float32))
    # 199: variance of d1
    feats.append(np.array([np.mean(d1*d1) - np.mean(d1)**2], dtype=np.float32))
    # 200: mean of window
    feats.append(np.array([np.mean(x)], dtype=np.float32))
    # 201: std of window
    feats.append(np.array([np.std(x)], dtype=np.float32))
    # 202: mean of first half
    feats.append(np.array([np.mean(x[:32])], dtype=np.float32))
    # 203: mean of second half
    feats.append(np.array([np.mean(x[32:])], dtype=np.float32))
    # 204: difference of half means
    feats.append(np.array([np.mean(x[32:]) - np.mean(x[:32])], dtype=np.float32))
    return np.concatenate(feats).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Extract features for all training windows
    F = 204
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = extract_features(X_raw[i])

    # Global normalization (mean, std per feature)
    mean = X_feat.mean(axis=0).astype(np.float32)
    std = X_feat.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    X = (X_feat - mean) / std

    # Logistic regression (2 classes) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, F, C, mean[F], std[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* featlin inference: ./infer weights.bin in.rec N
 * Computes 204 features per 64-byte window, normalizes, linear classification. */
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

static void extract_features(const unsigned char *win, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)win[i];
    float *f = feat;

    // 1-63: first differences
    float d1[63];
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i+1] - x[i];
        f[i] = d1[i];
    }
    // 64-125: second differences
    for (int i = 0; i < 62; i++) {
        f[63 + i] = d1[i+1] - d1[i];
    }
    // 126-188: absolute first differences
    for (int i = 0; i < 63; i++) {
        f[125 + i] = fabsf(d1[i]);
    }
    // 189-196: autocorrelation lags 1..8 (dot products)
    for (int lag = 1; lag <= 8; lag++) {
        float sum = 0.0f;
        for (int i = 0; i < 64 - lag; i++) sum += x[i] * x[i + lag];
        f[188 + lag - 1] = sum;
    }
    // 197: mean of |d1|
    float mean_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_abs_d1 += fabsf(d1[i]);
    f[196] = mean_abs_d1 / 63.0f;
    // 198: max of |d1|
    float max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float v = fabsf(d1[i]);
        if (v > max_abs_d1) max_abs_d1 = v;
    }
    f[197] = max_abs_d1;
    // 199: variance of d1
    float mean_d1 = 0.0f, mean_d1_sq = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean_d1 += d1[i];
        mean_d1_sq += d1[i] * d1[i];
    }
    mean_d1 /= 63.0f;
    mean_d1_sq /= 63.0f;
    f[198] = mean_d1_sq - mean_d1 * mean_d1;
    // 200: mean of window
    float mean_x = 0.0f;
    for (int i = 0; i < 64; i++) mean_x += x[i];
    f[199] = mean_x / 64.0f;
    // 201: std of window
    float mean_x_sq = 0.0f;
    for (int i = 0; i < 64; i++) mean_x_sq += x[i] * x[i];
    mean_x_sq /= 64.0f;
    f[200] = sqrtf(fmaxf(0.0f, mean_x_sq - mean_x * mean_x));
    // 202: mean of first half
    float mean_first = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    f[201] = mean_first / 32.0f;
    // 203: mean of second half
    float mean_last = 0.0f;
    for (int i = 32; i < 64; i++) mean_last += x[i];
    f[202] = mean_last / 32.0f;
    // 204: difference of half means
    f[203] = mean_last / 32.0f - mean_first / 32.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 204 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L*F*2 + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + F;
    const float *W    = std + F;
    const float *b    = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[204];
    float norm_feat[204];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int j = 0; j < F; j++) norm_feat[j] = (feat[j] - mean[j]) / std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += norm_feat[j] * W[(long)j * C + c];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```