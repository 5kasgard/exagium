```hypothesis
Family: label-anofeat — logistic regression on handcrafted anomaly-detection features computed
from the 64-byte window (instead of raw byte tables). Features: residual vs a centered running
median (width 7), first and second differences, quarter-window mean offsets, and 5 scalars
(high-frequency energy ratio, derivative zero-crossing rate, lag-1 autocorrelation, max |resid|,
resid std, resid kurtosis). Rationale: the three injected anomaly types are exactly what these
features expose — spikes dominate the median residual and second differences, level shifts show
up in quarter-mean offsets, frequency changes raise HF energy / zero crossings / change lag-1
autocorrelation — while a raw linear model on byte tables must learn each temporal pattern from
scratch with few positives (9.5%). Training is a standardized logistic regression (Adam), fully
deterministic, and inference is ~200 float ops + one width-7 median per item, far cheaper than a
64×256 table lookup. Result that would show it fails: dev accuracy at or below label-linear, or
no gain on the frequency-change subclass; then the handcrafted features miss generator structure.
```

```python
"""label-anofeat: logistic regression over handcrafted anomaly features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (float64): residual vs running median w=7 (64), first diff (63), second diff (62),
quarter-mean offsets (4), scalars [hf-energy ratio, derivative zero-crossing rate, lag-1
autocorr, max|resid|, resid std, resid kurtosis] (6) = 199. Standardized, Adam logistic.
Weights file: int32 magic 0x464F4E41, int32 nf; float32 mu[nf], sd[nf], w[nf], b (class-1 score)."""
import json, struct, sys

import numpy as np

NF_EXPECT = 199
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def medfilt7(x):
    p = np.pad(x, 3, mode="reflect")
    w = np.lib.stride_tricks.sliding_window_view(p, 7)
    return np.median(w, axis=-1)


def feats(x):
    x = x.astype(np.float64)
    m = x.mean()
    r = x - medfilt7(x)
    d1 = np.diff(x)
    d2 = np.diff(x, 2)
    q = np.array([x[i * 16:(i + 1) * 16].mean() - m for i in range(4)])
    var = x.var() + 1e-9
    hf = (d2 * d2).mean() / var
    s = np.sign(d1)
    zc = (np.diff(s) != 0).mean()
    a1 = ((x[:-1] - m) * (x[1:] - m)).sum() / ((x - m) ** 2).sum().clip(1e-12)
    rm, rs = r.mean(), r.std() + 1e-9
    rk = ((r - rm) ** 4).mean() / (rs ** 4 + 1e-12)
    return np.concatenate([r, d1, d2, q, [hf, zc, a1, np.abs(r).max(), r.std(), rk]])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = np.stack([feats(row) for row in X])
    assert F.shape[1] == NF_EXPECT
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, nf = Z.shape
    w = np.zeros(nf, np.float32)
    b = 0.0
    mw = np.zeros(nf, np.float32); vw = np.zeros(nf, np.float32)
    mb = vb = 0.0
    t = 0
    rng = np.random.default_rng(SEED)
    for _ in range(min(MAX_EPOCHS, -(-SAMPLES // n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logit = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logit))
            g = (p - yy).astype(np.float32) / len(yy)
            gw = z.T @ g + L2 * w
            gb = g.sum()
            t += 1
            mw *= 0.9; mw += 0.1 * gw; vw *= 0.999; vw += 0.001 * gw * gw
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x464F4E41, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the same 199 features per 64-byte window, standardizes, class-1 score = w.z + b.
 * Weights: int32 magic 0x464F4E41, int32 nf; float32 mu[nf], sd[nf], w[nf], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 199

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

static double med7(const double *v) { /* median of 7 */
    double a[7]; memcpy(a, v, sizeof a);
    for (int i = 1; i < 7; i++) { double x = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
    return a[3];
}

static int refl(int i, int n) {
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

static void features(const unsigned char *xb, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = (double)xb[i];
    double m = 0; for (int i = 0; i < D; i++) m += x[i]; m /= D;
    double var = 0; for (int i = 0; i < D; i++) { double d = x[i] - m; var += d * d; } var /= D;
    /* running median, width 7, reflect padding */
    double r[D];
    for (int i = 0; i < D; i++) {
        double w[7];
        for (int j = 0; j < 7; j++) w[j] = x[refl(i + j - 3, D)];
        r[i] = x[i] - med7(w);
    }
    double d1[D - 1], d2[D - 2];
    for (int i = 0; i < D - 1; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < D - 2; i++) d2[i] = x[i + 2] - 2 * x[i + 1] + x[i];
    int off = 0;
    for (int i = 0; i < D; i++) f[off++] = r[i];
    for (int i = 0; i < D - 1; i++) f[off++] = d1[i];
    for (int i = 0; i < D - 2; i++) f[off++] = d2[i];
    for (int q = 0; q < 4; q++) {
        double s = 0;
        for (int i = q * 16; i < (q + 1) * 16; i++) s += x[i];
        f[off++] = s / 16.0 - m;
    }
    double hfs = 0; for (int i = 0; i < D - 2; i++) hfs += d2[i] * d2[i];
    f[off++] = (hfs / (D - 2)) / (var + 1e-9);
    int ch = 0;
    for (int i = 0; i < D - 2; i++) {
        int s1 = (d1[i] > 0) - (d1[i] < 0), s2 = (d1[i + 1] > 0) - (d1[i + 1] < 0);
        if (s1 != s2) ch++;
    }
    f[off++] = (double)ch / (D - 2);
    double num = 0, den = 0;
    for (int i = 0; i < D; i++) { double d = x[i] - m; den += d * d; }
    for (int i = 0; i < D - 1; i++) num += (x[i] - m) * (x[i + 1] - m);
    f[off++] = num / (den + 1e-12);
    double mx = 0, rs = 0, rm = 0;
    for (int i = 0; i < D; i++) { if (r[i] > mx) mx = r[i]; rm += r[i]; }
    rm /= D;
    for (int i = 0; i < D; i++) rs += (r[i] - rm) * (r[i] - rm);
    rs = rs / D;
    f[off++] = mx;
    f[off++] = rs;
    double k4 = 0;
    for (int i = 0; i < D; i++) { double d = r[i] - rm; k4 += d * d * d * d; }
    f[off++] = k4 / D / ((rs * rs) + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 8 || hd[0] != 0x464F4E41 || hd[1] != NF ||
        nw != 8 + 4L * 3 * NF + 4) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(hd + 2), *sd = mu + NF, *w = sd + NF;
    float bf; memcpy(&bf, (const unsigned char *)(w + NF), 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s = (double)bf;
        for (int j = 0; j < NF; j++) {
            double sdj = sd[j] < 1e-6f ? 1e-6f : sd[j];
            s += (double)w[j] * ((f[j] - (double)mu[j]) / sdj);
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```