```hypothesis
Family: anofeat2 (statistical feature extractor + logistic regression).
Why: The anomaly types (spike, level shift, frequency change) create distinct signatures in differences, autocorrelation, and spectral content of 64-sample sinusoids. Hand-crafted features (32 dims: moments, diffs, autocorr lags 1-16, DFT mags 1-14) capture these efficiently. A linear classifier on top is fast, deterministic, and proved effective (anofeat got 0.9815); this version adds spectral features and tunes on the 20% holdout.
Failure signal: Dev accuracy ≤ 0.975 (below featlog 0.9795) or instructions/item > 20k (above featmlp 6403).
```

```python
"""anofeat2: Statistical features + logistic regression for anomaly detection.
Features (32): mean, std, min, max; d1 mean, std, max|·|, mean|·|; d2 mean, std, max|·|, mean|·|;
autocorr lags 1,2,3,4,8,16; DFT magnitudes at frequencies 1..14.
Standardized on train, trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=100, seed=1).
Weights: magic 0x414E4F46, version, n_feat=32, n_cls=2; float32 mean[32], scale[32], W[32,2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
N_FEAT, N_CLS = 32, 2
MAGIC = 0x414E4F46  # 'ANOF'
VERSION = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, 32) float32
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    col = 0
    # Basic stats (4)
    f[:, col] = x.mean(axis=1); col += 1
    f[:, col] = x.std(axis=1); col += 1
    f[:, col] = x.min(axis=1); col += 1
    f[:, col] = x.max(axis=1); col += 1
    # First differences (4)
    d1 = np.diff(x, axis=1)
    f[:, col] = d1.mean(axis=1); col += 1
    f[:, col] = d1.std(axis=1); col += 1
    f[:, col] = np.abs(d1).max(axis=1); col += 1
    f[:, col] = np.abs(d1).mean(axis=1); col += 1
    # Second differences (4)
    d2 = np.diff(d1, axis=1)
    f[:, col] = d2.mean(axis=1); col += 1
    f[:, col] = d2.std(axis=1); col += 1
    f[:, col] = np.abs(d2).max(axis=1); col += 1
    f[:, col] = np.abs(d2).mean(axis=1); col += 1
    # Autocorrelation at lags 1,2,3,4,8,16 (6)
    for lag in (1, 2, 3, 4, 8, 16):
        if lag < 64:
            x1 = x[:, :-lag]
            x2 = x[:, lag:]
            mu1 = x1.mean(axis=1)
            mu2 = x2.mean(axis=1)
            sd1 = x1.std(axis=1)
            sd2 = x2.std(axis=1)
            cov = ((x1 - mu1[:, None]) * (x2 - mu2[:, None])).mean(axis=1)
            corr = np.where((sd1 > 1e-8) & (sd2 > 1e-8), cov / (sd1 * sd2), 0.0)
            f[:, col] = corr
        else:
            f[:, col] = 0.0
        col += 1
    # DFT magnitudes at frequencies 1..14 (14)
    n_samples = 64
    for k in range(1, 15):
        re = np.zeros(n, dtype=np.float32)
        im = np.zeros(n, dtype=np.float32)
        for t in range(n_samples):
            angle = 2.0 * math.pi * k * t / n_samples
            ct = math.cos(angle)
            st = math.sin(angle)
            re += x[:, t] * ct
            im -= x[:, t] * st
        f[:, col] = np.sqrt(re * re + im * im)
        col += 1
    assert col == N_FEAT
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% (800) for validation, first 3200 for training
    n_train = 3200
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]

    F = extract_features(X)
    # Standardize on training split
    mean = F[train_idx].mean(axis=0)
    std = F[train_idx].std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    scale = 1.0 / std
    Z = (F - mean) * scale
    Z = Z.astype(np.float32)

    # Logistic regression (softmax for 2 classes)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(Zb, yy):
        S = Zb - Zb.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_val_acc = -1.0
    best_W, best_b = W.copy(), b.copy()
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_b = train_idx[order[s:s + BATCH]]
            z, yy = Z[idx_b], y[idx_b]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # Validation
        zv = Z[val_idx]
        pv = zv @ W + b
        pred = pv.argmax(axis=1)
        val_acc = (pred == y[val_idx]).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_W, best_b = W.copy(), b.copy()

    # Retrain on all data with best init (one epoch to adapt)
    W, b = best_W, best_b
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            z, yy = Z[idx_b], y[idx_b]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    out = struct.pack("<4i", MAGIC, VERSION, N_FEAT, N_CLS)
    out += mean.astype("<f4").tobytes()
    out += scale.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat2 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Features: 32 dims (moments, diffs, autocorr lags 1,2,3,4,8,16, DFT mags 1..14).
 * Weights: magic 0x414E4F46, version, n_feat=32, n_cls=2; float32 mean[32], scale[32], W[32*2], b[2]. */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Precomputed cos/sin for DFT at frequencies 1..14, 64 samples. */
static float cos_table[14][64];
static float sin_table[14][64];
static int tables_init = 0;

static void init_dft_tables(void) {
    if (tables_init) return;
    const float two_pi = 2.0f * 3.14159265358979323846f;
    for (int k = 0; k < 14; k++) {
        float f = (float)(k + 1);
        for (int t = 0; t < 64; t++) {
            float angle = two_pi * f * t / 64.0f;
            cos_table[k][t] = cosf(angle);
            sin_table[k][t] = sinf(angle);
        }
    }
    tables_init = 1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;

    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hd[1], n_feat = hd[2], n_cls = hd[3];
    if (version != 1 || n_feat != 32 || n_cls != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16L + 4L * (2L * n_feat + (long)n_feat * n_cls + n_cls);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *scale = mean + n_feat;
    const float *W = scale + n_feat;
    const float *b = W + (long)n_feat * n_cls;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32];
    float logits[2];
    init_dft_tables();

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert to float (0..255) */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        int col = 0;
        /* Basic stats */
        float sum = 0.0f, sum2 = 0.0f, xmin = 255.0f, xmax = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float mean_x = sum / 64.0f;
        float var_x = sum2 / 64.0f - mean_x * mean_x;
        float std_x = var_x > 0.0f ? sqrtf(var_x) : 0.0f;
        feat[col++] = mean_x;
        feat[col++] = std_x;
        feat[col++] = xmin;
        feat[col++] = xmax;

        /* First differences */
        float d1[63];
        float d1_sum = 0.0f, d1_sum2 = 0.0f, d1_maxabs = 0.0f, d1_abs_sum = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j + 1] - xf[j];
            d1[j] = d;
            d1_sum += d;
            d1_sum2 += d * d;
            float ad = fabsf(d);
            d1_abs_sum += ad;
            if (ad > d1_maxabs) d1_maxabs = ad;
        }
        float mean_d1 = d1_sum / 63.0f;
        float var_d1 = d1_sum2 / 63.0f - mean_d1 * mean_d1;
        float std_d1 = var_d1 > 0.0f ? sqrtf(var_d1) : 0.0f;
        feat[col++] = mean_d1;
        feat[col++] = std_d1;
        feat[col++] = d1_maxabs;
        feat[col++] = d1_abs_sum / 63.0f;

        /* Second differences */
        float d2[62];
        float d2_sum = 0.0f, d2_sum2 = 0.0f, d2_maxabs = 0.0f, d2_abs_sum = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = d1[j + 1] - d1[j];
            d2[j] = d;
            d2_sum += d;
            d2_sum2 += d * d;
            float ad = fabsf(d);
            d2_abs_sum += ad;
            if (ad > d2_maxabs) d2_maxabs = ad;
        }
        float mean_d2 = d2_sum / 62.0f;
        float var_d2 = d2_sum2 / 62.0f - mean_d2 * mean_d2;
        float std_d2 = var_d2 > 0.0f ? sqrtf(var_d2) : 0.0f;
        feat[col++] = mean_d2;
        feat[col++] = std_d2;
        feat[col++] = d2_maxabs;
        feat[col++] = d2_abs_sum / 62.0f;

        /* Autocorrelation at lags 1,2,3,4,8,16 */
        int lags[6] = {1, 2, 3, 4, 8, 16};
        for (int li = 0; li < 6; li++) {
            int lag = lags[li];
            if (lag < 64) {
                int m = 64 - lag;
                float sum1 = 0.0f, sum2 = 0.0f, sum12 = 0.0f, sum1sq = 0.0f, sum2sq = 0.0f;
                for (int j = 0; j < m; j++) {
                    float a = xf[j];
                    float b = xf[j + lag];
                    sum1 += a; sum2 += b;
                    sum12 += a * b;
                    sum1sq += a * a;
                    sum2sq += b * b;
                }
                float mu1 = sum1 / m, mu2 = sum2 / m;
                float cov = sum12 / m - mu1 * mu2;
                float var1 = sum1sq / m - mu1 * mu1;
                float var2 = sum2sq / m - mu2 * mu2;
                float corr = (var1 > 1e-8f && var2 > 1e-8f) ? cov / sqrtf(var1 * var2) : 0.0f;
                feat[col++] = corr;
            } else {
                feat[col++] = 0.0f;
            }
        }

        /* DFT magnitudes at frequencies 1..14 */
        for (int k = 0; k < 14; k++) {
            float re = 0.0f, im = 0.0f;
            for (int t = 0; t < 64; t++) {
                re += xf[t] * cos_table[k][t];
                im -= xf[t] * sin_table[k][t];
            }
            feat[col++] = sqrtf(re * re + im * im);
        }

        /* Standardize and classify */
        for (int c = 0; c < 2; c++) logits[c] = b[c];
        for (int f = 0; f < 32; f++) {
            float z = (feat[f] - mean[f]) * scale[f];
            logits[0] += z * W[f * 2 + 0];
            logits[1] += z * W[f * 2 + 1];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```