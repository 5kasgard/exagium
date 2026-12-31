```hypothesis
Family: label-temporal (linear classifier on hand-crafted temporal features).
Why: Anomalies (spikes, level shifts, frequency changes) in 64-sample sinusoids manifest in global statistics (mean, variance, range), difference statistics, and autocorrelation structure. A linear model on 16 cheap features captures these better than per-byte weights, with similar inference cost (~500 FLOPs/item).
Failure: If dev accuracy does not exceed label-linear, the features are insufficient for frequency-change anomalies.
```

```python
"""label-temporal: linear classifier on hand-crafted temporal features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (16): mean, variance, max, min, range, mean_abs_diff, var_diff, max_diff, min_diff,
autocorr lags 1-5, max_autocorr_1_10, dominant_lag.
Exports: magic 0x54454D50, n_feat, n_classes; float32 feat_mean[n_feat], feat_std[n_feat], W[n_feat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50
N_FEAT = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: variance
    f[:, 1] = x.var(axis=1)
    # 2: max, 3: min, 4: range
    f[:, 2] = x.max(axis=1)
    f[:, 3] = x.min(axis=1)
    f[:, 4] = f[:, 2] - f[:, 3]
    # differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 5: mean absolute diff
    f[:, 5] = np.abs(diff).mean(axis=1)
    # 6: var diff
    f[:, 6] = diff.var(axis=1)
    # 7: max diff, 8: min diff
    f[:, 7] = diff.max(axis=1)
    f[:, 8] = diff.min(axis=1)
    # autocorrelations lags 1-5
    xc = x - f[:, 0:1]
    denom = (xc * xc).sum(axis=1) + 1e-8
    for lag in range(1, 6):
        num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
        f[:, 8 + lag] = num / denom
    # 14: max autocorr for lags 1..10
    max_ac = np.zeros(n)
    dom_lag = np.zeros(n)
    for lag in range(1, 11):
        num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
        ac = num / denom
        mask = ac > max_ac
        max_ac[mask] = ac[mask]
        dom_lag[mask] = lag
    f[:, 14] = max_ac
    f[:, 15] = dom_lag
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X_bytes.shape[1] == 64

    F = compute_features(X_bytes)
    # normalize features
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0) + 1e-8
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    n, k = Z.shape
    assert k == N_FEAT

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Computes 16 temporal features from 64-byte window, normalizes, linear classification. */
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
    if (nw < 12 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * (n_feat * 2 + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], score[256];  // C <= 256

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = xi[0], minv = xi[0];
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        if (var < 0) var = 0;

        float sum_abs_diff = 0.0f, sum_diff = 0.0f, sum_diff2 = 0.0f;
        float max_diff = xi[1] - xi[0], min_diff = max_diff;
        for (int j = 0; j < 63; j++) {
            float d = xi[j + 1] - xi[j];
            sum_abs_diff += fabsf(d);
            sum_diff += d;
            sum_diff2 += d * d;
            if (d > max_diff) max_diff = d;
            if (d < min_diff) min_diff = d;
        }
        float mean_abs_diff = sum_abs_diff / 63.0f;
        float mean_diff = sum_diff / 63.0f;
        float var_diff = sum_diff2 / 63.0f - mean_diff * mean_diff;
        if (var_diff < 0) var_diff = 0;

        // centered signal for autocorr
        float xc[64];
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) {
            xc[j] = xi[j] - mean;
            denom += xc[j] * xc[j];
        }
        denom += 1e-8f;

        float ac[11] = {0};
        for (int lag = 1; lag <= 10; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j + lag];
            ac[lag] = num / denom;
        }

        feat[0] = mean;
        feat[1] = var;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;
        feat[5] = mean_abs_diff;
        feat[6] = var_diff;
        feat[7] = max_diff;
        feat[8] = min_diff;
        feat[9] = ac[1];
        feat[10] = ac[2];
        feat[11] = ac[3];
        feat[12] = ac[4];
        feat[13] = ac[5];
        feat[14] = ac[1];
        feat[15] = 1.0f;
        for (int lag = 1; lag <= 10; lag++) {
            if (ac[lag] > feat[14]) { feat[14] = ac[lag]; feat[15] = (float)lag; }
        }

        // normalize
        for (int f = 0; f < 16; f++) {
            z[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // linear scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < 16; f++) {
            const float *w = W + (long)f * C;
            float zf = z[f];
            for (int c = 0; c < C; c++) score[c] += zf * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```