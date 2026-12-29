```hypothesis
Family: feat-temporal — handcrafted temporal features + logistic regression.
Why: Anomalies (spike, level shift, frequency change) manifest in derivatives and spectral properties of the 64-sample windows. A small set of 12 interpretable features (global stats, 1st/2nd difference stats, autocorrelation, zero-crossings, half-window mean diff) captures these effects far better than raw per-byte z-scores. Logistic regression on these features is extremely fast at inference (≈800 FLOPs/item) and should beat label-linear's 0.94–0.95 accuracy, approaching the 0.98 frontier at a fraction of the cost.
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or inference cost > 5k instructions/item.
```
```python
"""feat-temporal: 12 handcrafted temporal features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights: magic(0x54454D50), n_feat(12), n_class(2), feat_mean[12], feat_std[12], W[12,2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8 -> (n, 12) float32
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)  # 0..255
    # 0: global mean
    f[:, 0] = x.mean(axis=1)
    # 1: global std
    f[:, 1] = x.std(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 2: mean of first diff
    f[:, 2] = d1.mean(axis=1)
    # 3: std of first diff
    f[:, 3] = d1.std(axis=1)
    # 4: max abs first diff
    f[:, 4] = np.abs(d1).max(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    # 5: mean of second diff
    f[:, 5] = d2.mean(axis=1)
    # 6: std of second diff
    f[:, 6] = d2.std(axis=1)
    # 7: max abs second diff
    f[:, 7] = np.abs(d2).max(axis=1)
    # 8: autocorrelation at lag 1 (Pearson on x_t, x_{t+1})
    x1 = x[:, :-1]
    x2 = x[:, 1:]
    mx1, mx2 = x1.mean(axis=1), x2.mean(axis=1)
    v1, v2 = x1.var(axis=1), x2.var(axis=1)
    cov = ((x1 - mx1[:, None]) * (x2 - mx2[:, None])).mean(axis=1)
    denom = np.sqrt(v1 * v2) + 1e-8
    f[:, 8] = cov / denom
    # 9: zero crossing rate of first differences
    # count sign changes in d1
    signs = np.sign(d1)
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    f[:, 9] = zc / 62.0  # normalize by max possible (62)
    # 10: high-frequency energy (sum of squared second differences)
    f[:, 10] = (d2 ** 2).sum(axis=1)
    # 11: half-window mean difference (level shift detector)
    half = 32
    f[:, 11] = x[:, half:].mean(axis=1) - x[:, :half].mean(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = compute_features(X)  # (n, 12)
    n, k = F.shape
    assert k == N_FEAT

    # z-score features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # logistic regression (softmax with 2 classes)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
    # magic, n_feat, n_class, feat_mean[12], feat_std[12], W[12,2], b[2]
    out = struct.pack("<3i", 0x54454D50, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-temporal inference: ./infer weights.bin in.rec N
 * Computes 12 temporal features per 64-byte window, z-scores, linear + softmax, argmax. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54454D50) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 12 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + (size_t)n_feat * 2 * 2 + (size_t)n_feat * C + C; /* floats */
    if (nw != 12 + (long)expected * 4) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, 12 + expected * 4); return 3; }

    const float *fm = (const float *)(hd + 3);
    const float *fs = fm + n_feat;
    const float *W  = fs + n_feat;          // [n_feat, C] row-major
    const float *b  = W + (size_t)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], z[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to float once */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 0: global mean */
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        /* 1: global std */
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        /* first differences d1[63] */
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j + 1] - xf[j];

        /* 2: mean d1 */
        float sum_d1 = 0.0f;
        for (int j = 0; j < 63; j++) sum_d1 += d1[j];
        feat[2] = sum_d1 / 63.0f;

        /* 3: std d1 */
        float var_d1 = 0.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - feat[2]; var_d1 += d * d; }
        feat[3] = sqrtf(var_d1 / 63.0f);

        /* 4: max |d1| */
        float max_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > max_abs_d1) max_abs_d1 = a; }
        feat[4] = max_abs_d1;

        /* second differences d2[62] */
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];

        /* 5: mean d2 */
        float sum_d2 = 0.0f;
        for (int j = 0; j < 62; j++) sum_d2 += d2[j];
        feat[5] = sum_d2 / 62.0f;

        /* 6: std d2 */
        float var_d2 = 0.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - feat[5]; var_d2 += d * d; }
        feat[6] = sqrtf(var_d2 / 62.0f);

        /* 7: max |d2| */
        float max_abs_d2 = 0.0f;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > max_abs_d2) max_abs_d2 = a; }
        feat[7] = max_abs_d2;

        /* 8: autocorrelation lag 1 */
        float mx1 = 0.0f, mx2 = 0.0f, v1 = 0.0f, v2 = 0.0f, cov = 0.0f;
        for (int j = 0; j < 63; j++) { mx1 += xf[j]; mx2 += xf[j + 1]; }
        mx1 /= 63.0f; mx2 /= 63.0f;
        for (int j = 0; j < 63; j++) {
            float d1_ = xf[j] - mx1;
            float d2_ = xf[j + 1] - mx2;
            v1 += d1_ * d1_;
            v2 += d2_ * d2_;
            cov += d1_ * d2_;
        }
        v1 /= 63.0f; v2 /= 63.0f; cov /= 63.0f;
        feat[8] = cov / (sqrtf(v1 * v2) + 1e-8f);

        /* 9: zero crossing rate of d1 */
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if ((d1[j] > 0 && d1[j + 1] < 0) || (d1[j] < 0 && d1[j + 1] > 0)) zc++;
        }
        feat[9] = (float)zc / 62.0f;

        /* 10: high-frequency energy (sum d2^2) */
        float hf = 0.0f;
        for (int j = 0; j < 62; j++) hf += d2[j] * d2[j];
        feat[10] = hf;

        /* 11: half-window mean diff */
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        feat[11] = sum_second / 32.0f - sum_first / 32.0f;

        /* z-score */
        for (int f = 0; f < 12; f++) z[f] = (feat[f] - fm[f]) / fs[f];

        /* linear + softmax (argmax) */
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 12; f++) {
            score[0] += z[f] * W[f * 2 + 0];
            score[1] += z[f] * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```