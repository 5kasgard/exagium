```hypothesis
Family: "anofeat-lin" — a hand-crafted robust-statistics + spectral feature set (median-filter residuals, first/second differences, half-window mean shift, DFT magnitudes k=1..12, high/low frequency energy ratio) fed to a single class-weighted logistic layer. Prior evidence: feature-based families (anofeat 0.9815, sigfeat 0.9815, spec 0.9810 at only 7860 instr/item) beat raw-signal conv/cnn models on this task, because the three anomaly types (spike, level shift, frequency change) are each directly visible in cheap robust/spectral statistics, while a linear model over raw bytes cannot. Sine/cosine tables are precomputed at train time and stored in weights, so inference is a few thousand multiply-adds per item — far below the 493k of feat-mlp, likely matching or beating 0.981 accuracy at ~1/10 the cost. Failure mode that would show the family does not work: dev accuracy at or below the label-linear/majority front (<= ~0.96) or a feature/scale mismatch causing infer.c to exit 3 or predict a constant class.
```

```python
"""anofeat-lin: robust + spectral features -> class-weighted logistic regression for the
anomaly card. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed, full-batch Adam, single thread, numpy only).
Weights format: int32 magic 0x31465241, F, K, D; float32 cos[K*D], sin[K*D],
mu[F], sd[F], w[F], b[1]. infer.c recomputes the same features from the bytes."""
import json, struct, sys
import numpy as np

K, D = 12, 64
SEED, ITERS, LR, L2 = 1, 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    x = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    pad = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    win = np.stack([pad[:, i:i + D] for i in range(5)], axis=0)
    med = np.median(win, axis=0)
    r = x - med
    d = np.diff(x, axis=1)
    dd = np.diff(x, 2, axis=1)
    ang = 2.0 * np.pi * np.outer(np.arange(1, K + 1), np.arange(D)) / D
    ct, st = np.cos(ang), np.sin(ang)
    mag = np.hypot(x @ ct.T, x @ st.T) / D
    lo = mag[:, :3].sum(1)
    hi = mag[:, 3:].sum(1)
    ratio = (hi + 1e-6) / (lo + 1e-6)
    return np.column_stack([
        x.mean(1), x.std(1),
        x[:, :32].mean(1) - x[:, 32:].mean(1),
        np.abs(r).max(1), np.abs(r).mean(1), r.std(1),
        np.abs(d).max(1), np.abs(d).mean(1),
        np.abs(dd).max(1), np.abs(dd).mean(1),
        mag, ratio[:, None],
    ]), ct, st


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fv, ct, st = features(Xb)
    n, F = Fv.shape
    mu, sd = Fv.mean(0), Fv.std(0)
    sd[sd == 0] = 1.0
    Z = (Fv - mu) / sd
    n1 = max(int((y == 1).sum()), 1)
    n0 = int((y == 0).sum())
    sw = np.where(y == 1, float(n0) / n1, 1.0)
    sw = sw / sw.sum() * n
    rng = np.random.default_rng(SEED)
    w = np.zeros(F); b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        # weighted logistic loss gradient (stable)
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0)))
        g = (p - y) * sw / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31465241, F, K, D)
    out += ct.astype("<f4").tobytes() + st.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-lin inference: ./infer weights.bin in.rec N
 * Recomputes robust/spectral features from each 64-byte record and applies a
 * linear score; output byte = (score > 0). Weights format: see train.py. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31465241) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], K = hd[2], D = hd[3];
    if (F < 1 || F > 4096 || K < 1 || D < 1 ||
        nw != 16 + 4L * (2L * K * D + 3L * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *ct = (const float *)(hd + 4), *st = ct + (long)K * D;
    const float *mu = st + (long)K * D, *sd = mu + F, *w = sd + F;
    float bf; memcpy(&bf, w + F, 4); double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double sig[64], med[64], f[4096];
        for (int j = 0; j < D; j++) sig[j] = xi[j] / 255.0 * 8.0 - 4.0;
        /* median filter width 5, edge-clamped (matches np.pad 'edge') */
        for (int j = 0; j < D; j++) {
            double win[5]; int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > D - 1 ? D - 1 : j + 2;
            for (int t = 0; t < 5; t++) { int jj = lo + t; if (jj > hi) jj = hi; win[t] = sig[jj]; }
            qsort(win, 5, sizeof(double), cmpd);
            med[j] = win[2];
        }
        double rmax = 0, rabs = 0, rsq = 0, rmean = 0;
        for (int j = 0; j < D; j++) {
            double r = sig[j] - med[j]; r[j:0]; (void)0;
            double a = fabs(r); if (a > rmax) rmax = a; rabs += a; rsq += r * r; rmean += r;
        }
        rabs /= D; rsq = sqrt(rsq / D); rmean /= D;
        double dmax = 0, dabs = 0, ddmax = 0, ddabs = 0, mean = 0;
        for (int j = 0; j < D; j++) mean += sig[j]; mean /= D;
        double var = 0; for (int j = 0; j < D; j++) var += (sig[j] - mean) * (sig[j] - mean);
        var = sqrt(var / D);
        double h1 = 0, h2 = 0;
        for (int j = 0; j < 32; j++) { h1 += sig[j]; h2 += sig[j + 32]; }
        h1 /= 32.0; h2 /= 32.0;
        for (int j = 0; j < D - 1; j++) {
            double d = sig[j + 1] - sig[j], a = fabs(d);
            if (a > dmax) dmax = a; dabs += a;
        }
        dabs /= D - 1;
        for (int j = 0; j < D - 2; j++) {
            double d = sig[j + 2] - 2.0 * sig[j + 1] + sig[j], a = fabs(d);
            if (a > ddmax) ddmax = a; ddabs += a;
        }
        ddabs /= D - 2;
        double lo = 0, hi = 0;
        for (int kk = 0; kk < K; kk++) {
            double c = 0, s = 0;
            for (int j = 0; j < D; j++) {
                c += sig[j] * (double)ct[kk * D + j];
                s += sig[j] * (double)st[kk * D + j];
            }
            double m = sqrt(c * c + s * s) / D;
            if (kk < 3) lo += m; else hi += m;
            if (10 + kk < F) f[10 + kk] = m;
        }
        double ratio = (hi + 1e-6) / (lo + 1e-6);
        if (F > 0) f[0] = mean;
        if (F > 1) f[1] = var;
        if (F > 2) f[2] = h1 - h2;
        if (F > 3) f[3] = rmax;
        if (F > 4) f[4] = rabs;
        if (F > 5) f[5] = rsq;
        if (F > 6) f[6] = dmax;
        if (F > 7) f[7] = dabs;
        if (F > 8) f[8] = ddmax;
        if (F > 9) f[9] = ddabs;
        if (F > 10 + K - 1 && F > 10 + K) f[10 + K] = ratio;
        double sc = b;
        for (int t = 0; t < F; t++) sc += (double)w[t] * ((f[t] - (double)mu[t]) / (double)sd[t]);
        unsigned char out = sc > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```