```hypothesis
Anomalies in quantized sinusoids (spikes, level shifts, frequency changes) create strong signals in local derivatives and global moments. A small MLP on engineered features (per-position z-scored values, first differences, window mean/std/min/max/range, lag-1 autocorrelation) captures these patterns with ~2.4k parameters. This should exceed label-linear's 0.9695 and approach the 0.9880 SOTA at far lower inference cost than CNNs. Failure would be dev accuracy < 0.975 or inference > 15k instructions/item.
```
```python
"""feat-mlp: Engineered features + small MLP for anomaly detection.
Features: 64 per-position z-scored samples, 63 first differences, 5 global moments (mean,std,min,max,range), 1 autocorr lag-1 = 133 features.
MLP: 133 -> 16 ReLU -> 2 linear. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x46454D31, n_feat, hidden, classes; float32 feat_mean[n_feat], feat_std[n_feat], W1[n_feat][hidden], b1[hidden], W2[hidden][classes], b2[classes]."""
import json, math, struct, sys

import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454D31  # 'FEM1'
N_FEAT = 133  # 64 pos + 63 diff + 5 moments + 1 autocorr


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_raw_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    xf = X.astype(np.float64)
    # per-position values
    f[:, :64] = xf
    # first differences
    f[:, 64:127] = xf[:, 1:] - xf[:, :-1]
    # global moments
    mean = xf.mean(axis=1)
    std = xf.std(axis=1)
    f[:, 127] = mean
    f[:, 128] = std
    f[:, 129] = xf.min(axis=1)
    f[:, 130] = xf.max(axis=1)
    f[:, 131] = f[:, 130] - f[:, 129]  # range
    # autocorr lag 1
    xc = xf - mean[:, None]
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (n - 1) * std * std
    with np.errstate(divide='ignore', invalid='ignore'):
        ac1 = np.where(den > 0, num / den, 0.0)
    f[:, 132] = ac1
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    # Compute raw features and normalization stats
    F_raw = compute_raw_features(X)
    feat_mean = F_raw.mean(axis=0)
    feat_std = F_raw.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    F = ((F_raw - feat_mean) / feat_std).astype(np.float32)

    n, d = F.shape
    assert d == N_FEAT

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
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
            z, yy = F[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # backward
            g = softmax_grad(logits, yy)  # (B, C)
            g_W2 = h_relu.T @ g + L2 * W2
            g_b2 = g.sum(0)
            g_h = g @ W2.T
            g_h[h <= 0] = 0  # ReLU mask
            g_W1 = z.T @ g_h + L2 * W1
            g_b1 = g_h.sum(0)
            grads = [g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, HIDDEN, C)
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
/* feat-mlp inference: ./infer weights.bin in.rec N
 * Features: 64 pos, 63 diff, 5 moments, 1 autocorr = 133. MLP: 133->16 ReLU->2. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x46454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], hidden = hd[2], C = hd[3];
    if (n_feat != 133 || hidden != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * hidden + hidden + hidden * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + (long)n_feat * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *h = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Per-position values (0..63)
        for (int j = 0; j < 64; j++) feat[j] = (xf[j] - feat_mean[j]) / feat_std[j];

        // First differences (64..126)
        for (int j = 0; j < 63; j++) {
            float diff = xf[j+1] - xf[j];
            feat[64 + j] = (diff - feat_mean[64 + j]) / feat_std[64 + j];
        }

        // Global moments
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float std = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; std += d * d; }
        std = sqrtf(std / 64.0f);
        float xmin = xf[0], xmax = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < xmin) xmin = xf[j]; if (xf[j] > xmax) xmax = xf[j]; }
        float range = xmax - xmin;

        feat[127] = (mean - feat_mean[127]) / feat_std[127];
        feat[128] = (std - feat_mean[128]) / feat_std[128];
        feat[129] = (xmin - feat_mean[129]) / feat_std[129];
        feat[130] = (xmax - feat_mean[130]) / feat_std[130];
        feat[131] = (range - feat_mean[131]) / feat_std[131];

        // Autocorr lag 1
        float ac1 = 0.0f;
        if (std > 0.0f) {
            float num = 0.0f;
            for (int j = 0; j < 63; j++) num += (xf[j] - mean) * (xf[j+1] - mean);
            ac1 = num / (63.0f * std * std);
        }
        feat[132] = (ac1 - feat_mean[132]) / feat_std[132];

        // MLP forward: 133 -> 16 ReLU -> 2
        for (int u = 0; u < hidden; u++) {
            float sum = b1[u];
            for (int j = 0; j < n_feat; j++) sum += feat[j] * W1[(long)j * hidden + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < hidden; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```