```hypothesis
Family: label-temporal (multi-scale temporal statistics + logistic regression).
Why: Anomalies (spikes, level shifts, frequency changes) create distinct temporal signatures
     that raw per-byte linear models miss. Computing cheap statistics (mean, std, min, max,
     diff stats) at multiple scales (1, 2, 4, 8, 16, 32, 64) captures these patterns with
     ~50 features. Logistic regression on these features should beat per-byte linear at
     similar inference cost (two passes over 64 bytes + small dot product).
Failure: If dev accuracy <= label-linear, or inference cost > 2x label-linear.
```

```python
"""label-temporal: multi-scale temporal statistics + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic(0x54454D50), d=64, nfeat, C=2; float32 feat_mean[nfeat], feat_std[nfeat],
         weight[nfeat], bias[C] (C=2). Inference computes features, z-scores, dot+argmax."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = []

    # Global stats
    feats.append(x.mean(axis=1))
    feats.append(x.std(axis=1))
    feats.append(x.min(axis=1))
    feats.append(x.max(axis=1))
    feats.append(x.max(axis=1) - x.min(axis=1))

    # First differences
    dx = x[:, 1:] - x[:, :-1]
    feats.append(dx.mean(axis=1))
    feats.append(dx.std(axis=1))
    feats.append(np.abs(dx).max(axis=1))
    feats.append(dx.min(axis=1))
    feats.append(dx.max(axis=1))
    feats.append((dx > 0).sum(axis=1).astype(np.float32) / 63.0)  # zero-crossing rate proxy

    # Second differences
    d2x = dx[:, 1:] - dx[:, :-1]
    feats.append(d2x.mean(axis=1))
    feats.append(d2x.std(axis=1))
    feats.append(np.abs(d2x).max(axis=1))

    # Multi-scale chunk stats
    for scale in (2, 4, 8, 16, 32):
        nchunks = 64 // scale
        chunks = x.reshape(n, nchunks, scale)
        chunk_means = chunks.mean(axis=2)
        chunk_stds = chunks.std(axis=2)
        feats.append(chunk_means.mean(axis=1))
        feats.append(chunk_means.std(axis=1))
        feats.append(chunk_stds.mean(axis=1))
        feats.append(chunk_stds.max(axis=1))
        # chunk min/max range
        chunk_mins = chunks.min(axis=2)
        chunk_maxs = chunks.max(axis=2)
        feats.append((chunk_maxs - chunk_mins).mean(axis=1))
        feats.append((chunk_maxs - chunk_mins).max(axis=1))

    # Energy in first diff (frequency change proxy)
    feats.append((dx * dx).sum(axis=1))
    # Energy in second diff
    feats.append((d2x * d2x).sum(axis=1))

    F = np.stack(feats, axis=1).astype(np.float32)  # (n, nfeat)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = compute_features(X)
    n, nfeat = F.shape

    # Z-score features using training statistics
    rng = np.random.default_rng(SEED)
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    # Logistic regression (same as label-linear H=0)
    W = np.zeros((nfeat, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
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
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # magic=0x54454D50 ("TEMP"), d=64, nfeat, C=2
    out = struct.pack("<4i", 0x54454D50, 64, nfeat, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal inference: ./infer weights.bin in.rec N
 * Computes multi-scale temporal features, z-scores, linear classification. */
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

#define D 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != D || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2L * nfeat + (long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + nfeat;
    const float *W = feat_std + nfeat;
    const float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to float
        float xf[D];
        for (int j = 0; j < D; j++) xf[j] = (float)xi[j];

        int fidx = 0;
        // Global stats
        float sum = 0, sum2 = 0, xmin = 255, xmax = 0;
        for (int j = 0; j < D; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float mean = sum / D;
        float std = sqrtf(fmaxf(0, sum2 / D - mean * mean));
        feat[fidx++] = mean;
        feat[fidx++] = std;
        feat[fidx++] = xmin;
        feat[fidx++] = xmax;
        feat[fidx++] = xmax - xmin;

        // First differences
        float dx[D-1];
        float dx_sum = 0, dx_sum2 = 0, dx_absmax = 0, dx_min = 0, dx_max = 0, dx_pos = 0;
        for (int j = 0; j < D-1; j++) {
            float v = xf[j+1] - xf[j];
            dx[j] = v;
            dx_sum += v; dx_sum2 += v * v;
            float av = fabsf(v);
            if (av > dx_absmax) dx_absmax = av;
            if (v < dx_min) dx_min = v;
            if (v > dx_max) dx_max = v;
            if (v > 0) dx_pos += 1;
        }
        float dx_mean = dx_sum / 63;
        float dx_std = sqrtf(fmaxf(0, dx_sum2 / 63 - dx_mean * dx_mean));
        feat[fidx++] = dx_mean;
        feat[fidx++] = dx_std;
        feat[fidx++] = dx_absmax;
        feat[fidx++] = dx_min;
        feat[fidx++] = dx_max;
        feat[fidx++] = dx_pos / 63.0f;

        // Second differences
        float d2x_sum = 0, d2x_sum2 = 0, d2x_absmax = 0;
        for (int j = 0; j < D-2; j++) {
            float v = dx[j+1] - dx[j];
            d2x_sum += v; d2x_sum2 += v * v;
            float av = fabsf(v);
            if (av > d2x_absmax) d2x_absmax = av;
        }
        float d2x_mean = d2x_sum / 62;
        float d2x_std = sqrtf(fmaxf(0, d2x_sum2 / 62 - d2x_mean * d2x_mean));
        feat[fidx++] = d2x_mean;
        feat[fidx++] = d2x_std;
        feat[fidx++] = d2x_absmax;

        // Multi-scale chunk stats
        int scales[5] = {2, 4, 8, 16, 32};
        for (int si = 0; si < 5; si++) {
            int scale = scales[si];
            int nchunks = D / scale;
            float chunk_means[32], chunk_stds[32], chunk_mins[32], chunk_maxs[32];
            for (int c = 0; c < nchunks; c++) {
                float cs = 0, cs2 = 0, cmin = 255, cmax = 0;
                for (int s = 0; s < scale; s++) {
                    float v = xf[c * scale + s];
                    cs += v; cs2 += v * v;
                    if (v < cmin) cmin = v;
                    if (v > cmax) cmax = v;
                }
                chunk_means[c] = cs / scale;
                chunk_stds[c] = sqrtf(fmaxf(0, cs2 / scale - chunk_means[c] * chunk_means[c]));
                chunk_mins[c] = cmin;
                chunk_maxs[c] = cmax;
            }
            float cm_mean = 0, cm_std = 0, cs_mean = 0, cs_max = 0, cr_mean = 0, cr_max = 0;
            for (int c = 0; c < nchunks; c++) {
                cm_mean += chunk_means[c];
                float cr = chunk_maxs[c] - chunk_mins[c];
                cs_mean += chunk_stds[c];
                if (chunk_stds[c] > cs_max) cs_max = chunk_stds[c];
                cr_mean += cr;
                if (cr > cr_max) cr_max = cr;
            }
            cm_mean /= nchunks;
            for (int c = 0; c < nchunks; c++) {
                float d = chunk_means[c] - cm_mean;
                cm_std += d * d;
            }
            cm_std = sqrtf(cm_std / nchunks);
            cs_mean /= nchunks;
            cr_mean /= nchunks;
            feat[fidx++] = cm_mean;
            feat[fidx++] = cm_std;
            feat[fidx++] = cs_mean;
            feat[fidx++] = cs_max;
            feat[fidx++] = cr_mean;
            feat[fidx++] = cr_max;
        }

        // Energy in first diff
        float dx_energy = 0;
        for (int j = 0; j < D-1; j++) dx_energy += dx[j] * dx[j];
        feat[fidx++] = dx_energy;

        // Energy in second diff
        float d2x_energy = 0;
        for (int j = 0; j < D-2; j++) {
            float v = dx[j+1] - dx[j];
            d2x_energy += v * v;
        }
        feat[fidx++] = d2x_energy;

        // Z-score and classify
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < C; c++) scores[c] += z * W[(long)f * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```