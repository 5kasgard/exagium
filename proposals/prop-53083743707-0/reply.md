```hypothesis
Family: statlog (statistical features + logistic regression). The anomalies (spike, level shift, frequency change) manifest in simple statistics: max absolute first difference catches spikes, mean difference between halves catches level shifts, autocorrelation drops catch frequency changes. A linear model on 12 handcrafted features should exceed label-linear's 0.9695 at a fraction of the cost (12×2 weights vs 64×256). If dev accuracy ≤ 0.9695 the features are insufficient.
```
```python
"""statlog: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x414E4F4D, d_feat, H=0, C; float32 mean[d_feat], std[d_feat], W[d_feat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
D_FEAT = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, 12) float32
    n = X.shape[0]
    f = np.zeros((n, D_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std
    f[:, 2] = x.max(axis=1) - x.min(axis=1)        # range
    diff1 = np.diff(x, axis=1)                     # (n, 63)
    f[:, 3] = np.abs(diff1).mean(axis=1)           # mean |diff1|
    f[:, 4] = np.abs(diff1).max(axis=1)            # max |diff1|
    diff2 = np.diff(x, n=2, axis=1)                # (n, 62)
    f[:, 5] = np.abs(diff2).mean(axis=1)           # mean |diff2|
    f[:, 6] = np.abs(diff2).max(axis=1)            # max |diff2|
    # autocorrelation at lags 1,2,3
    for lag, col in [(1, 7), (2, 8), (3, 9)]:
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        mu1 = x1.mean(axis=1, keepdims=True)
        mu2 = x2.mean(axis=1, keepdims=True)
        v1 = ((x1 - mu1) ** 2).mean(axis=1)
        v2 = ((x2 - mu2) ** 2).mean(axis=1)
        cov = ((x1 - mu1) * (x2 - mu2)).mean(axis=1)
        denom = np.sqrt(v1 * v2)
        f[:, col] = np.where(denom > 1e-8, cov / denom, 0.0)
    f[:, 10] = (diff1 ** 2).sum(axis=1)            # high-freq energy
    f[:, 11] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)  # level shift
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)               # (n, 12)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)  # normalized features

    n, d = Z.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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

    # pack weights
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || d != 12) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W  = sd + d;
    const float *b  = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], z[12], score[2];
    unsigned char rec_out[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* feature 0: mean */
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        /* feature 1: std */
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        /* feature 2: range */
        float mn = xf[0], mx = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < mn) mn = xf[j]; if (xf[j] > mx) mx = xf[j]; }
        feat[2] = mx - mn;

        /* first differences */
        float diff1[63];
        for (int j = 0; j < 63; j++) diff1[j] = xf[j + 1] - xf[j];
        /* feature 3: mean |diff1| */
        float sum_abs1 = 0.0f, max_abs1 = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(diff1[j]); sum_abs1 += a; if (a > max_abs1) max_abs1 = a; }
        feat[3] = sum_abs1 / 63.0f;
        feat[4] = max_abs1;

        /* second differences */
        float diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = xf[j + 2] - 2.0f * xf[j + 1] + xf[j];
        float sum_abs2 = 0.0f, max_abs2 = 0.0f;
        for (int j = 0; j < 62; j++) { float a = fabsf(diff2[j]); sum_abs2 += a; if (a > max_abs2) max_abs2 = a; }
        feat[5] = sum_abs2 / 62.0f;
        feat[6] = max_abs2;

        /* autocorrelation lags 1,2,3 */
        for (int lag = 1, col = 7; lag <= 3; lag++, col++) {
            int m = 64 - lag;
            float mu1 = 0.0f, mu2 = 0.0f;
            for (int j = 0; j < m; j++) { mu1 += xf[j]; mu2 += xf[j + lag]; }
            mu1 /= m; mu2 /= m;
            float v1 = 0.0f, v2 = 0.0f, cov = 0.0f;
            for (int j = 0; j < m; j++) {
                float d1 = xf[j] - mu1;
                float d2 = xf[j + lag] - mu2;
                v1 += d1 * d1;
                v2 += d2 * d2;
                cov += d1 * d2;
            }
            v1 /= m; v2 /= m; cov /= m;
            float denom = sqrtf(v1 * v2);
            feat[col] = (denom > 1e-8f) ? cov / denom : 0.0f;
        }

        /* feature 10: high-freq energy (sum diff1^2) */
        float energy = 0.0f;
        for (int j = 0; j < 63; j++) energy += diff1[j] * diff1[j];
        feat[10] = energy;

        /* feature 11: level shift (mean first half - mean second half) */
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        feat[11] = sum_first / 32.0f - sum_second / 32.0f;

        /* normalize */
        for (int j = 0; j < 12; j++) z[j] = (feat[j] - mu[j]) / sd[j];

        /* linear scores */
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < 12; j++) {
            score[0] += z[j] * W[j * 2 + 0];
            score[1] += z[j] * W[j * 2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        rec_out[0] = best;
        put_rec(stdout, rec_out, 1);
    }
    return 0;
}
```