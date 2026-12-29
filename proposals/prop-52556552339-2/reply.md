```hypothesis
Family: "label-resid" — a per-position residual feature model. Since the card says normal windows are noisy
sinusoids with per-position statistics fixed by the generator, I estimate each byte position's mean/sd from
the *unlabeled-positive-free* (class 0) training rows, convert each window to z-scores r_j, and classify with
logistic regression on 16 hand-picked statistics of r: extremes (max r, -min r, max |r|), aggregate shape
(mean, std, mean r^2, mean |r|, range), dynamics (max |1st diff|, max |2nd diff|, std of 1st diff), tail
counts (fraction r>3, r<-3), and sliding 8-sample window means (max/min |mean|) that specifically catch level
shifts; plus an absolute-residual half-split difference. Spikes dominate max r, level shifts dominate the
sliding-mean features, frequency changes dominate the difference features — all are near-linearly separable
in these statistics, which the 64*256-entry byte-table linear family can only approximate with many more
parameters. Train: zero-initialized Adam on standardized features, fully deterministic, seconds of runtime.
Result showing failure: if dev accuracy of this family does not exceed label-linear (and cost/item is not
substantially lower), the residual statistics are not capturing the injected anomaly types and the family
should be dropped.
```

```python
"""label-resid: per-position z-score residual statistics + logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: zero init, single thread)
Weights format: int32 magic 0x52534431, d, F, C; then float32 mu[d], invsd[d], W[F][C], b[C].
mu/invsd are per-position mean and 1/sd estimated on class-0 training rows; W,b are the folded
(standardization-absorbed) logistic weights so infer.c needs no extra state."""
import json, struct, sys

import numpy as np

D = 64
NF = 16
MAGIC = 0x52534431
EPS_SD = 1e-3
STEPS, LR, L2 = 20000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mu, inv):
    # X: (n, D) int; r: z-scored residuals; all features in float64.
    r = (X.astype(np.float64) - mu[None, :]) * inv[None, :]
    d1 = np.diff(r, axis=1)                      # (n, D-1)
    d2 = r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2]  # (n, D-2)
    cs = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(r, axis=1)], axis=1)
    w = (cs[:, 8:] - cs[:, :-8]) / 8.0           # sliding 8-sample means
    F = [
        r.max(axis=1),
        -r.min(axis=1),
        r.mean(axis=1),
        r.std(axis=1),
        np.abs(r).max(axis=1),
        (r * r).mean(axis=1),
        np.abs(d2).max(axis=1),
        d1.std(axis=1),
        (r > 3.0).sum(axis=1) / D,
        (r < -3.0).sum(axis=1) / D,
        np.abs(w).max(axis=1),
        np.abs(w).min(axis=1),
        np.abs(r).mean(axis=1),
        r.max(axis=1) - r.min(axis=1),
        np.abs(d1).max(axis=1),
        np.abs(r[:, 32:]).max(axis=1) - np.abs(r[:, :32]).max(axis=1),
    ]
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    # Per-position statistics from class-0 rows only (94%+ of train), deterministic.
    X0 = X[y == 0]
    mu = X0.mean(axis=0).astype(np.float64)
    sd = X0.std(axis=0)
    sd[sd < EPS_SD] = EPS_SD
    inv = 1.0 / sd
    Ftr = features(X, mu, inv)                   # (n, NF)
    fmu = Ftr.mean(axis=0)
    fsd = Ftr.std(axis=0)
    fsd[fsd < EPS_SD] = EPS_SD
    Z = (Ftr - fmu) / fsd
    n = Z.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0

    # Full-batch Adam logistic regression, zero init => deterministic.
    W = np.zeros((NF, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        g = (P - Y) / n
        gW = Z.T @ g + L2 * W
        gb = g.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    # Fold feature standardization into the weights: score = W2.feat + b2.
    W2 = W * fsd[:, None]
    b2 = b - (W * fsd[:, None] * fmu[:, None]).sum(axis=0)

    out = struct.pack("<4i", MAGIC, D, NF, C)
    out += mu.astype("<f4").tobytes()
    out += inv.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads weights (magic 0x52534431, d, F, C; float32 mu[d], invsd[d], W[F][C], b[C]), recomputes the
 * 16 residual features per 64-byte window in double precision, scores both classes, writes the argmax
 * class as a one-byte record (4-byte little-endian length 1, then the byte). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 16
#define MAGIC 0x52534431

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

static void put_rec(FILE *f, unsigned char c) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f); fwrite(&c, 1, 1, f);
}

static void features(const unsigned char *x, const float *mu, const float *inv, double *F) {
    double r[D], d1[D - 1], w[D - 7];
    double cs[D + 1];
    cs[0] = 0.0;
    for (int j = 0; j < D; j++) {
        r[j] = ((double)x[j] - (double)mu[j]) * (double)inv[j];
        cs[j + 1] = cs[j] + r[j];
    }
    for (int j = 0; j < D - 1; j++) d1[j] = r[j + 1] - r[j];
    double d2max = 0.0;
    for (int j = 0; j < D - 2; j++) {
        double v = fabs(r[j + 2] - 2.0 * r[j + 1] + r[j]);
        if (v > d2max) d2max = v;
    }
    for (int j = 0; j < D - 7; j++) w[j] = (cs[j + 8] - cs[j]) / 8.0;
    double rmax = r[0], rmin = r[0], amax = fabs(r[0]), asum = 0.0, sqsum = 0.0;
    double d1max = fabs(d1[0]), d1sum = 0.0, d1sq = 0.0, wmax = fabs(w[0]), wmin = fabs(w[0]);
    int gt3 = 0, lt3 = 0;
    double afirst = fabs(r[0]), alast = fabs(r[0]);
    for (int j = 0; j < D; j++) {
        if (r[j] > rmax) rmax = r[j];
        if (r[j] < rmin) rmin = r[j];
        if (fabs(r[j]) > amax) amax = fabs(r[j]);
        asum += r[j]; sqsum += r[j] * r[j];
        if (r[j] > 3.0) gt3++;
        if (r[j] < -3.0) lt3++;
        if (j < 32 && fabs(r[j]) > afirst) afirst = fabs(r[j]);
        if (j >= 32 && fabs(r[j]) > alast) alast = fabs(r[j]);
    }
    for (int j = 0; j < D - 1; j++) {
        if (fabs(d1[j]) > d1max) d1max = fabs(d1[j]);
        d1sum += d1[j]; d1sq += d1[j] * d1[j];
    }
    for (int j = 0; j < D - 7; j++) {
        if (fabs(w[j]) > wmax) wmax = fabs(w[j]);
        if (fabs(w[j]) < wmin) wmin = fabs(w[j]);
    }
    double rmean = asum / D;
    double rstd = sqrt(sqsum / D - rmean * rmean);
    double d1mean = d1sum / (D - 1);
    double d1std = sqrt(d1sq / (D - 1) - d1mean * d1mean);
    F[0] = rmax;
    F[1] = -rmin;
    F[2] = rmean;
    F[3] = rstd;
    F[4] = amax;
    F[5] = sqsum / D;
    F[6] = d2max;
    F[7] = d1std;
    F[8] = (double)gt3 / D;
    F[9] = (double)lt3 / D;
    F[10] = wmax;
    F[11] = wmin;
    F[12] = fabs(asum) / D;
    F[13] = rmax - rmin;
    F[14] = d1max;
    F[15] = alast - afirst;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd0, hd1, hd2, hd3;
    memcpy(&hd0, wb, 4); memcpy(&hd1, wb + 4, 4); memcpy(&hd2, wb + 8, 4); memcpy(&hd3, wb + 12, 4);
    if (hd0 != (int32_t)MAGIC || hd1 != D || hd2 != NF || hd3 != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16 + 4L * (D + D + (long)NF * 2 + 2);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *inv = mu + D;
    const float *W = inv + D;
    const float *b = W + (long)NF * 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, mu, inv, F);
        double s0 = (double)b[0], s1 = (double)b[1];
        for (int j = 0; j < NF; j++) {
            s0 += F[j] * (double)W[(long)j * 2 + 0];
            s1 += F[j] * (double)W[(long)j * 2 + 1];
        }
        put_rec(stdout, s1 > s0 ? 1 : 0);
    }
    free(wb); free(x);
    return 0;
}
```