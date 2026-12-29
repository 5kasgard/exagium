```hypothesis
Family: label-tsfeat (time-series handcrafted features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) manifest as distinct deviations in temporal statistics (mean, variance, differences, autocorrelation). A small set of 12 handcrafted features captures these globally, avoiding per-position overfitting and reducing inference to a few dozen FLOPs per window.
Failure signal: If dev accuracy does not exceed label-linear by ≥1% (absolute) or inference cost exceeds 2× label-linear, the feature set is insufficient or too costly.
```

```python
"""label-tsfeat: handcrafted time-series features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 12
MAGIC = 0x54534654  # "TSFT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (64,) uint8 -> (12,) float64
    x = x.astype(np.float64)
    d = x[1:] - x[:-1]          # 63 first differences
    d2 = d[1:] - d[:-1]         # 62 second differences
    mu = x.mean()
    sg = x.std()
    feats = np.empty(N_FEAT, dtype=np.float64)
    feats[0] = mu
    feats[1] = sg
    feats[2] = x.max()
    feats[3] = x.min()
    feats[4] = d.mean()
    feats[5] = d.std()
    feats[6] = np.abs(d).max()
    feats[7] = d2.mean()
    feats[8] = d2.std()
    feats[9] = np.abs(d2).max()
    # autocorrelation at lag 1
    xm = x - mu
    num = np.sum(xm[:-1] * xm[1:])
    den = np.sum(xm * xm)
    feats[10] = num / den if den > 0 else 0.0
    # zero crossings of first differences
    feats[11] = np.sum(d[:-1] * d[1:] < 0)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    rng = np.random.default_rng(SEED)

    # extract features
    F = np.zeros((n, N_FEAT), dtype=np.float64)
    for i in range(n):
        F[i] = extract_features(X_bytes[i])

    # normalize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std  # (n, N_FEAT)
    Z = Z.astype(np.float32)

    C = card["classes"]  # 2
    # logistic regression weights: W (N_FEAT, C), b (C,)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    # magic (u32), n_feat (u32), f_mean[12] (f32), f_std[12] (f32), W[12,2] (f32), b[2] (f32)
    out = struct.pack("<II", MAGIC, N_FEAT)
    out += f_mean.astype(np.float32).tobytes()
    out += f_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat infer: ./infer weights.bin in.rec N
 * Computes 12 handcrafted features per 64-byte window, normalizes, linear score, outputs class 0/1. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x54534654) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hdr[1];
    if (n_feat != 12) { fprintf(stderr, "unexpected n_feat %d\n", n_feat); return 3; }
    long expected = 8 + 12L * 4 * 4; /* magic, n_feat, mean[12], std[12], W[12*2], b[2] */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(wb + 8);
    const float *f_std  = f_mean + 12;
    const float *W      = f_std + 12;      /* 12 x 2 */
    const float *b      = W + 24;          /* 2 */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute features in double */
        double xd[64];
        for (int j = 0; j < 64; j++) xd[j] = (double)xi[j];
        double d[63], d2[62];
        for (int j = 0; j < 63; j++) d[j] = xd[j+1] - xd[j];
        for (int j = 0; j < 62; j++) d2[j] = d[j+1] - d[j];

        double mu = 0, sg = 0, xmax = xd[0], xmin = xd[0];
        for (int j = 0; j < 64; j++) { mu += xd[j]; if (xd[j] > xmax) xmax = xd[j]; if (xd[j] < xmin) xmin = xd[j]; }
        mu /= 64.0;
        for (int j = 0; j < 64; j++) { double diff = xd[j] - mu; sg += diff * diff; }
        sg = sqrt(sg / 64.0);

        double d_mean = 0, d_std = 0, d_abs_max = 0;
        for (int j = 0; j < 63; j++) { d_mean += d[j]; double ad = fabs(d[j]); if (ad > d_abs_max) d_abs_max = ad; }
        d_mean /= 63.0;
        for (int j = 0; j < 63; j++) { double diff = d[j] - d_mean; d_std += diff * diff; }
        d_std = sqrt(d_std / 63.0);

        double d2_mean = 0, d2_std = 0, d2_abs_max = 0;
        for (int j = 0; j < 62; j++) { d2_mean += d2[j]; double ad = fabs(d2[j]); if (ad > d2_abs_max) d2_abs_max = ad; }
        d2_mean /= 62.0;
        for (int j = 0; j < 62; j++) { double diff = d2[j] - d2_mean; d2_std += diff * diff; }
        d2_std = sqrt(d2_std / 62.0);

        /* autocorrelation lag 1 */
        double num = 0, den = 0;
        for (int j = 0; j < 63; j++) { double xm1 = xd[j] - mu, xm2 = xd[j+1] - mu; num += xm1 * xm2; den += xm1 * xm1; }
        double acf1 = (den > 0) ? num / den : 0.0;

        /* zero crossings of first differences */
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d[j] * d[j+1] < 0) zc++;

        double feats[12] = {mu, sg, xmax, xmin, d_mean, d_std, d_abs_max, d2_mean, d2_std, d2_abs_max, acf1, (double)zc};

        /* normalize and compute scores for two classes */
        float score[2] = {b[0], b[1]};
        for (int f = 0; f < 12; f++) {
            double z = (feats[f] - f_mean[f]) / f_std[f];
            score[0] += (float)z * W[f * 2 + 0];
            score[1] += (float)z * W[f * 2 + 1];
        }
        out_byte = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```