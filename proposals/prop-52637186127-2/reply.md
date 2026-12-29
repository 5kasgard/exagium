```hypothesis
Family: automlp (autocorrelation features + small MLP). The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) distort the periodic structure. Autocorrelation at lags 1–10 plus difference statistics capture periodicity and transients with only ~19 features. A tiny 19→16→2 MLP on these features should exceed linear accuracy at far lower cost than CNNs. Failure: dev accuracy ≤ label-linear (≈0.92) or inference cost > 50k instructions/item.
```
```python
"""automlp: autocorrelation features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic=0x4155544D ('AUTM'), n_feat, n_hidden, n_classes
  float32 W1[n_feat][n_hidden], b1[n_hidden], W2[n_hidden][n_classes], b2[n_classes]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_HIDDEN = 16
N_FEAT = 19  # 10 autocorr + 3 dx + 3 d2x + 3 (max,min,std)
N_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 19) float32 features."""
    n = X_bytes.shape[0]
    # normalize to approx [-4, 4], zero-mean per window
    x = (X_bytes.astype(np.float32) - 127.5) * (8.0 / 255.0)  # (n, 64)
    x -= x.mean(axis=1, keepdims=True)
    # stats
    x_max = x.max(axis=1)
    x_min = x.min(axis=1)
    x_std = x.std(axis=1)
    # autocorrelation lags 1..10
    denom = (x * x).sum(axis=1) + 1e-8
    ac = np.zeros((n, 10), dtype=np.float32)
    for lag in range(1, 11):
        ac[:, lag - 1] = (x[:, :-lag] * x[:, lag:]).sum(axis=1) / denom
    # first differences
    dx = x[:, 1:] - x[:, :-1]  # (n, 63)
    dx_mean = dx.mean(axis=1)
    dx_std = dx.std(axis=1)
    dx_maxabs = np.abs(dx).max(axis=1)
    # second differences
    d2x = dx[:, 1:] - dx[:, :-1]  # (n, 62)
    d2x_mean = d2x.mean(axis=1)
    d2x_std = d2x.std(axis=1)
    d2x_maxabs = np.abs(d2x).max(axis=1)
    feats = np.column_stack([
        x_max, x_min, x_std,
        ac,
        dx_mean, dx_std, dx_maxabs,
        d2x_mean, d2x_std, d2x_maxabs,
    ]).astype(np.float32)
    assert feats.shape == (n, N_FEAT)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    Z = extract_features(X_bytes)  # (n, 19)
    rng = np.random.default_rng(SEED)

    # Xavier init
    W1 = (rng.uniform(-1, 1, (N_FEAT, N_HIDDEN)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(N_HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HIDDEN, N_CLASSES)) * math.sqrt(6.0 / N_HIDDEN)).astype(np.float32)
    b2 = np.zeros(N_CLASSES, np.float32)
    params = [W1, b1, W2, b2]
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
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)  # (B, C)
            # backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T * (h > 0)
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

    # pack weights
    magic = 0x4155544D  # 'AUTM'
    out = struct.pack("<4I", magic, N_FEAT, N_HIDDEN, N_CLASSES)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* automlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class index per record.
 * Weights: magic=0x4155544D, n_feat=19, n_hidden=16, n_classes=2,
 *          float32 W1[19][16], b1[16], W2[16][2], b2[2] */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4155544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_hidden = hd[2], n_classes = hd[3];
    if (n_feat != 19 || n_hidden != 16 || n_classes != 2) {
        fprintf(stderr, "bad weights dims: %d %d %d\n", n_feat, n_hidden, n_classes); return 3;
    }
    long expected = 16 + 4L * (n_feat * n_hidden + n_hidden + n_hidden * n_classes + n_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + n_feat * n_hidden;
    const float *W2 = b1 + n_hidden;
    const float *b2 = W2 + n_hidden * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * n_hidden);
    float *logits = malloc(sizeof(float) * n_classes);
    float *feat = malloc(sizeof(float) * n_feat);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* normalize to [-4,4], zero-mean */
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += (xi[j] - 127.5f) * (8.0f / 255.0f);
        float mean = sum / 64.0f;
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = (xi[j] - 127.5f) * (8.0f / 255.0f) - mean;

        /* stats */
        float x_max = xc[0], x_min = xc[0], x_sq = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = xc[j];
            if (v > x_max) x_max = v;
            if (v < x_min) x_min = v;
            x_sq += v * v;
        }
        float x_std = sqrtf(x_sq / 64.0f + 1e-8f);

        /* autocorrelation lags 1..10 */
        float ac[10];
        for (int lag = 1; lag <= 10; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j + lag];
            ac[lag - 1] = num / (x_sq + 1e-8f);
        }

        /* first differences */
        float dx_sum = 0.0f, dx_sq = 0.0f, dx_maxabs = 0.0f;
        float dx[63];
        for (int j = 0; j < 63; j++) {
            float v = xc[j + 1] - xc[j];
            dx[j] = v;
            dx_sum += v;
            dx_sq += v * v;
            float av = v >= 0 ? v : -v;
            if (av > dx_maxabs) dx_maxabs = av;
        }
        float dx_mean = dx_sum / 63.0f;
        float dx_std = sqrtf(dx_sq / 63.0f + 1e-8f);

        /* second differences */
        float d2x_sum = 0.0f, d2x_sq = 0.0f, d2x_maxabs = 0.0f;
        for (int j = 0; j < 62; j++) {
            float v = dx[j + 1] - dx[j];
            d2x_sum += v;
            d2x_sq += v * v;
            float av = v >= 0 ? v : -v;
            if (av > d2x_maxabs) d2x_maxabs = av;
        }
        float d2x_mean = d2x_sum / 62.0f;
        float d2x_std = sqrtf(d2x_sq / 62.0f + 1e-8f);

        /* pack features: 3 + 10 + 3 + 3 = 19 */
        int f = 0;
        feat[f++] = x_max;
        feat[f++] = x_min;
        feat[f++] = x_std;
        for (int j = 0; j < 10; j++) feat[f++] = ac[j];
        feat[f++] = dx_mean;
        feat[f++] = dx_std;
        feat[f++] = dx_maxabs;
        feat[f++] = d2x_mean;
        feat[f++] = d2x_std;
        feat[f++] = d2x_maxabs;

        /* forward: h = ReLU(feat @ W1 + b1) */
        for (int u = 0; u < n_hidden; u++) {
            float acc = b1[u];
            for (int j = 0; j < n_feat; j++) acc += feat[j] * W1[j * n_hidden + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }
        /* logits = h @ W2 + b2 */
        for (int c = 0; c < n_classes; c++) {
            float acc = b2[c];
            for (int u = 0; u < n_hidden; u++) acc += h[u] * W2[u * n_classes + c];
            logits[c] = acc;
        }
        /* argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```