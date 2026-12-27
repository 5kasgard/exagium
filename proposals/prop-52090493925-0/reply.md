```hypothesis
Family: feat-logit — hand-crafted signal-shape features + logistic regression.
The task is injected anomalies (spikes, level shifts, frequency changes) on quantized
sinusoids. A linear model on raw byte values (label-linear) must learn these shapes
position-by-position from ~4000 examples; features like residual-from-median-filter,
first/second differences, and diff statistics are the direct invariants of all three
anomaly types, so a linear model on ~136 such features should learn far more from
far less data, and infer is one pass of cheap arithmetic per record.
Training is full-batch Adam on the features (deterministic, no RNG); the decision
threshold is tuned on the card's tuning split (last 20% of train.in) to maximize
accuracy, which matters under 10% class imbalance. Failure mode: if dev accuracy of
feat-logit is <= label-linear's, the hand-crafted features are not capturing the
injected anomaly types and the family should be dropped.
```

```python
"""feat-logit: shape features + logistic regression for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, full-batch Adam, no RNG)
Features per 64-byte window: 64 residuals vs a 3-point median filter, 64 first
differences, 8 window summaries (136 total). Standardized; linear score + bias.
Weights file: int32 magic 0x414E4F31, int32 F; float32 mu[F], invsd[F], w[F];
float32 bias, threshold (tuned on the tuning split = last 20% of train.in)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

F_SUM = 8
D = 64
EPOCHS, LR, L2 = 4000, 0.05, 1e-3
MAGIC = 0x414E4F31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    n = Xb.shape[0]
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = np.zeros((n, 2 * D + F_SUM))
    Xp = np.pad(X, ((0, 0), (1, 1)), mode="edge")
    stack = np.stack([Xp[:, :-2], Xp[:, 1:-1], Xp[:, 2:]], axis=2)
    med = np.median(stack, axis=2)
    F[:, :D] = X - med
    d = np.zeros_like(X)
    d[:, 1:] = X[:, 1:] - X[:, :-1]
    F[:, D:2 * D] = d
    dd = np.zeros_like(X)
    dd[:, 2:] = d[:, 2:] - d[:, 1:-1]
    F[:, 2 * D + 0] = np.abs(F[:, :D]).max(1)
    F[:, 2 * D + 1] = np.abs(F[:, :D]).mean(1)
    F[:, 2 * D + 2] = np.abs(d).max(1)
    F[:, 2 * D + 3] = np.abs(d).mean(1)
    F[:, 2 * D + 4] = d.std(1)
    F[:, 2 * D + 5] = np.abs(dd).max(1)
    F[:, 2 * D + 6] = np.abs(dd).mean(1)
    F[:, 2 * D + 7] = X.max(1) - X.min(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = Xb.shape[0]
    F = feats(Xb)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w)
    mb = vb = 0.0
    for t in range(1, EPOCHS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # tune decision threshold on the tuning split: last 20% of train.in, file order
    ts = int(n * 0.8)
    sc = Z[ts:] @ w + b
    yt = y[ts:]
    order = np.argsort(sc, kind="stable")
    so, yo = sc[order], yt[order]
    neg = float((yt == 0).sum()); pos = float((yt == 1).sum())
    fp, tp = 0.0, 0.0
    best_t, best_acc = -1e18, -1.0
    cands = [so[0] - 1.0]
    cands += [(so[i] + so[i + 1]) / 2.0 for i in range(len(so) - 1)]
    cands += [so[-1] + 1.0]
    j = 0
    for c in cands:
        while j < len(so) and so[j] <= c:
            if yo[j] == 0: fp += 1
            else: tp += 1
            j += 1
        acc = ((neg - fp) + tp) / (neg + pos)
        if acc > best_acc + 1e-15:
            best_acc, best_t = acc, c
    out = struct.pack("<2i", MAGIC, Z.shape[1])
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()  # stored as sd; infer divides
    out += w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, best_t)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-logit infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x414E4F31, int32 F; float32 mu[F], sd[F], w[F]; float32 bias, threshold.
 * Features (must match train.py): x = byte*(8/255)-4; residual vs 3-point median (edge-padded);
 * first diffs (d[0]=0); summaries: max|r|, mean|r|, max|d|, mean|d|, sd(d), max|dd|, mean|dd|, range(x). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define FS 8
#define NF (2 * D + FS)
#define MAGIC 0x414E4F31

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) b = c;
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || *(int32_t *)wb != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F != NF || nw != 8 + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float bias, thr;
    memcpy(&bias, w + F, 4);
    memcpy(&thr, w + F + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    double X[D], r[D], d[D], dd[D], f[NF];
    double sm[3];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        const unsigned char *xi = x + pos + 4;
        pos += 4 + k;
        for (int j = 0; j < D; j++) X[j] = xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < D; j++) {
            sm[0] = X[j > 0 ? j - 1 : 0];
            sm[1] = X[j];
            sm[2] = X[j < D - 1 ? j + 1 : D - 1];
            r[j] = X[j] - med3(sm[0], sm[1], sm[2]);
        }
        d[0] = 0.0;
        for (int j = 1; j < D; j++) d[j] = X[j] - X[j - 1];
        dd[0] = dd[1] = 0.0;
        for (int j = 2; j < D; j++) dd[j] = d[j] - d[j - 1];
        for (int j = 0; j < D; j++) { f[j] = r[j]; f[D + j] = d[j]; }
        double maxr = 0, sumr = 0, maxd = 0, sumd = 0, sumd2 = 0;
        double maxdd = 0, sumdd = 0, xmin = X[0], xmax = X[0];
        for (int j = 0; j < D; j++) {
            double ar = fabs(r[j]), ad = fabs(d[j]), add = fabs(dd[j]);
            if (ar > maxr) maxr = ar;
            sumr += ar;
            if (ad > maxd) maxd = ad;
            sumd += d[j]; sumd2 += d[j] * d[j];
            if (add > maxdd) maxdd = add;
            sumdd += add;
            if (X[j] < xmin) xmin = X[j];
            if (X[j] > xmax) xmax = X[j];
        }
        double md = sumd / D, sdd = sumd2 / D - md * md;
        if (sdd < 0) sdd = 0;
        f[2 * D + 0] = maxr;          f[2 * D + 1] = sumr / D;
        f[2 * D + 2] = maxd;          f[2 * D + 3] = fabs(sumd) / D;
        f[2 * D + 4] = sdd > 0 ? sqrt(sdd) : 0.0;
        f[2 * D + 5] = maxdd;         f[2 * D + 6] = sumdd / D;
        f[2 * D + 7] = xmax - xmin;
        double s = (double)bias;
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] != 0.0f ? (double)sd[j] : 1.0f);
            s += z * (double)w[j];
        }
        out1 = (unsigned char)(s > (double)thr ? 1 : 0);
        put_rec(stdout, &out1, 1);
    }
    (void)cmpd;
    return 0;
}
```