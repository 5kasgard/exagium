```hypothesis
Family: label-spectral (logistic regression on 8 temporal features: mean, variance, autocorrelations at lags 1,2,3,4,8,16).
Why: Normal windows are noisy sinusoids; anomalies (spikes, level shifts, frequency changes) perturb temporal structure and moments.
Per-byte linear model ignores temporal correlations. These 8 features capture periodicity, DC shift, and broadband disruption
with minimal compute. If dev accuracy does not beat label-linear, the features are insufficient for the anomaly types.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
N_FEAT = 8
LAGS = [1, 2, 3, 4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    Xf = X.astype(np.float32)
    n = Xf.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    feats[:, 0] = Xf.mean(axis=1)
    feats[:, 1] = Xf.var(axis=1)
    for i, lag in enumerate(LAGS):
        x = Xf[:, :-lag]
        y = Xf[:, lag:]
        mx = x.mean(axis=1)
        my = y.mean(axis=1)
        cov = ((x - mx[:, None]) * (y - my[:, None])).mean(axis=1)
        vx = x.var(axis=1)
        vy = y.var(axis=1)
        feats[:, 2 + i] = cov / (np.sqrt(vx * vy) + 1e-8)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = compute_features(X)
    # normalize features
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    n, k = Z.shape  # k == N_FEAT
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, n_feat, C, f_mean[n_feat], f_std[n_feat], W[n_feat*C], b[C]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (C < 1 || C > 256 || n_feat != 8) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 12L + 4L * n_feat * 2 + 4L * n_feat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + n_feat;
    const float *W      = f_std + n_feat;
    const float *b      = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], score[256];  // C <= 256

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        feat[0] = mean;
        feat[1] = var;

        int lags[6] = {1, 2, 3, 4, 8, 16};
        for (int li = 0; li < 6; li++) {
            int lag = lags[li];
            float mx = 0.0f, my = 0.0f, cov = 0.0f, vx = 0.0f, vy = 0.0f;
            int m = 64 - lag;
            for (int j = 0; j < m; j++) {
                float a = (float)xi[j];
                float b = (float)xi[j + lag];
                mx += a; my += b;
            }
            mx /= m; my /= m;
            for (int j = 0; j < m; j++) {
                float a = (float)xi[j] - mx;
                float b = (float)xi[j + lag] - my;
                cov += a * b;
                vx += a * a;
                vy += b * b;
            }
            cov /= m; vx /= m; vy /= m;
            feat[2 + li] = cov / (sqrtf(vx * vy) + 1e-8f);
        }

        // normalize
        for (int f = 0; f < n_feat; f++) {
            feat[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        // linear scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float wf = feat[f];
            for (int c = 0; c < C; c++) score[c] += wf * W[(long)f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```