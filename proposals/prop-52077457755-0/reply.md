```hypothesis
Family "anostat-lin": a fixed statistical/spectral feature extractor (moments, first/second differences, half-window mean/std shift, 5-tap moving-average residual, Goertzel magnitudes at k=1..8 over the full window and k=1..6 per half, half-to-full frequency ratios and dominant-frequency disagreement) fed to a single L2-regularized logistic layer trained with class-balanced Adam. The three injected anomaly types (spike, level shift, frequency change) are each directly captured by a small set of these features, so a linear head on ~40 deterministic features should approach the ~0.98 of feat-mlp at a few thousand instructions per item — far below 493588, and below the 8789 of anomfeat if the C extractor is lean. Everything is computed in double, clipped identically in train and infer, so the two agree. Falsification: if dev accuracy lands near the majority floor (0.895) or clearly under label-linear (~0.96), the linear head on these features is insufficient and the family fails.
```

```python
"""anostat-lin: fixed statistical/spectral features + class-balanced logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
weights.bin: int32 magic 0x414E4631, int32 NF, then float64 mu[NF], sd[NF], w[NF], b."""
import json, struct, sys
import numpy as np

NF = 40
FREQ = 2.0 * np.pi / 64.0
MAGIC = 0x414E4631


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(x):
    f = np.empty(NF)
    n = 64
    h = 32
    d1 = np.diff(x)
    d2 = np.diff(d1)
    f[0] = x.mean()
    f[1] = x.std()
    f[2] = x.max() - x.min()
    f[3] = np.abs(d1).max()
    f[4] = np.abs(d1).mean()
    f[5] = d1.std()
    f[6] = np.abs(d2).max()
    f[7] = x[h:].mean() - x[:h].mean()
    f[8] = x[:h].std()
    f[9] = x[h:].std()
    c = np.concatenate(([0.0], np.cumsum(x)))
    ma = np.empty(n)
    for j in range(n):
        a = j - 2 if j >= 2 else 0
        b = j + 2 if j + 2 < n else n - 1
        ma[j] = (c[b + 1] - c[a]) / 5.0
    f[10] = np.abs(x - ma).max()
    t = np.arange(n)
    for i, k in enumerate(range(1, 9)):
        ck = np.cos(FREQ * k * t)
        sk = np.sin(FREQ * k * t)
        f[11 + i] = np.sqrt((x * ck).sum() ** 2 + (x * sk).sum() ** 2) / 32.0
    t1 = np.arange(h)
    t2 = np.arange(h, n)
    m1 = np.empty(6)
    m2 = np.empty(6)
    for i, k in enumerate(range(1, 7)):
        c1 = np.cos(FREQ * k * t1); s1 = np.sin(FREQ * k * t1)
        c2 = np.cos(FREQ * k * t2); s2 = np.sin(FREQ * k * t2)
        m1[i] = np.sqrt((x[:h] * c1).sum() ** 2 + (x[:h] * s1).sum() ** 2) / 16.0
        m2[i] = np.sqrt((x[h:] * c2).sum() ** 2 + (x[h:] * s2).sum() ** 2) / 16.0
    f[19:25] = m1
    f[25:31] = m2
    f[31:37] = m2 / (m1 + 1e-6)
    f[37] = abs(int(m1.argmax()) - int(m2.argmax()))
    f[38] = np.abs(d1[:h - 1]).max()
    f[39] = np.abs(d1[h - 1:]).max()
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = np.array([feats(row.astype(np.float64) * 8.0 / 255.0 - 4.0) for row in X])
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = np.clip((F - mu) / sd, -10.0, 10.0)
    n = len(y)
    npos = y.sum()
    pw = (n - npos) / max(npos, 1.0)
    sw = np.where(y > 0.5, pw, 1.0)
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = 0.0; vb = 0.0
    lr, l2, b1, b2, eps = 0.05, 1e-3, 0.9, 0.999, 1e-8
    for t in range(1, 3001):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        r = (p - y) * sw / n
        gw = Z.T @ r + l2 * w
        gb = r.sum()
        mw = b1 * mw + (1 - b1) * gw; vw = b2 * vw + (1 - b2) * gw * gw
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb
        w -= lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    out = struct.pack("<ii", MAGIC, NF)
    out += np.concatenate([mu, sd, np.append(w, b)]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anostat-lin: ./infer weights.bin in.rec N  (one byte out per record: class 0/1)
 * weights: int32 magic 0x414E4631, int32 NF=40, float64 mu[NF], sd[NF], w[NF], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NF 40
static const double FREQ = 2.0 * 3.141592653589793 / 64.0;
static double cosF[8][64], sinF[8][64], cosH[6][32], sinH[6][32];

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static double F[NF];
static double mu[NF], sd[NF], W[NF], bias;

static void compute(const unsigned char *b) {
    double x[64], d1[63], d2[62], c[65], ma[64], m1[6], m2[6];
    int n = 64, h = 32;
    for (int j = 0; j < n; j++) x[j] = b[j] * 8.0 / 255.0 - 4.0;
    for (int j = 0; j < 63; j++) d1[j] = x[j + 1] - x[j];
    for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
    double s = 0, mn = x[0], mx = x[0];
    for (int j = 0; j < n; j++) { s += x[j]; if (x[j] < mn) mn = x[j]; if (x[j] > mx) mx = x[j]; }
    double mean = s / n;
    double v = 0;
    for (int j = 0; j < n; j++) v += (x[j] - mean) * (x[j] - mean);
    F[0] = mean; F[1] = sqrt(v / n); F[2] = mx - mn;
    double a3 = 0, a4 = 0, v5 = 0, a6 = 0;
    for (int j = 0; j < 63; j++) {
        double ad = fabs(d1[j]);
        if (ad > a3) a3 = ad; a4 += ad; v5 += d1[j] * d1[j];
    }
    F[3] = a3; F[4] = a4 / 63.0; F[5] = sqrt(v5 / 63.0 - (a4 / 63.0) * (a4 / 63.0));
    for (int j = 0; j < 62; j++) { double ad = fabs(d2[j]); if (ad > a6) a6 = ad; }
    F[6] = a6;
    double s1 = 0, s2 = 0, v1 = 0, v2 = 0;
    for (int j = 0; j < h; j++) s1 += x[j];
    for (int j = h; j < n; j++) s2 += x[j];
    double m1h = s1 / h, m2h = s2 / h;
    for (int j = 0; j < h; j++) { v1 += (x[j] - m1h) * (x[j] - m1h); v2 += (x[j + h] - m2h) * (x[j + h] - m2h); }
    F[7] = m2h - m1h; F[8] = sqrt(v1 / h); F[9] = sqrt(v2 / h);
    c[0] = 0;
    for (int j = 0; j < n; j++) c[j + 1] = c[j] + x[j];
    double a10 = 0;
    for (int j = 0; j < n; j++) {
        int lo = j >= 2 ? j - 2 : 0, hi = j + 2 < n ? j + 2 : n - 1;
        ma[j] = (c[hi + 1] - c[lo]) / 5.0;
        double ad = fabs(x[j] - ma[j]);
        if (ad > a10) a10 = ad;
    }
    F[10] = a10;
    for (int i = 0; i < 8; i++) {
        double cr = 0, si = 0;
        for (int j = 0; j < n; j++) { cr += x[j] * cosF[i][j]; si += x[j] * sinF[i][j]; }
        F[11 + i] = sqrt(cr * cr + si * si) / 32.0;
    }
    int best1 = 0, best2 = 0;
    for (int i = 0; i < 6; i++) {
        double c1 = 0, s1_ = 0, c2 = 0, s2_ = 0;
        for (int j = 0; j < h; j++) { c1 += x[j] * cosH[i][j]; s1_ += x[j] * sinH[i][j]; }
        for (int j = 0; j < h; j++) { c2 += x[j + h] * cosH[i][j]; s2_ += x[j + h] * sinH[i][j]; }
        m1[i] = sqrt(c1 * c1 + s1_ * s1_) / 16.0;
        m2[i] = sqrt(c2 * c2 + s2_ * s2_) / 16.0;
        if (m1[i] > m1[best1]) best1 = i;
        if (m2[i] > m2[best2]) best2 = i;
        F[19 + i] = m1[i];
        F[25 + i] = m2[i];
        F[31 + i] = m2[i] / (m1[i] + 1e-6);
    }
    F[37] = best1 > best2 ? best1 - best2 : best2 - best1;
    double a38 = 0, a39 = 0;
    for (int j = 0; j < h - 1; j++) { double ad = fabs(d1[j]); if (ad > a38) a38 = ad; }
    for (int j = h - 1; j < 63; j++) { double ad = fabs(d1[j]); if (ad > a39) a39 = ad; }
    F[38] = a38; F[39] = a39;
}

static void put_rec(FILE *f, unsigned char v) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f);
    fwrite(&v, 1, 1, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x414E4631 || nf != NF || nw != 8 + (long)nf * 8 * 3 + 8) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *dv = (const double *)(wb + 8);
    for (int i = 0; i < NF; i++) mu[i] = dv[i];
    for (int i = 0; i < NF; i++) sd[i] = dv[NF + i];
    for (int i = 0; i < NF; i++) W[i] = dv[2 * NF + i];
    bias = dv[3 * NF];
    for (int k = 1; k <= 8; k++)
        for (int j = 0; j < 64; j++) {
            cosF[k - 1][j] = cos(FREQ * k * j);
            sinF[k - 1][j] = sin(FREQ * k * j);
        }
    for (int k = 1; k <= 6; k++)
        for (int j = 0; j < 32; j++) {
            cosH[k - 1][j] = cos(FREQ * k * j);
            sinH[k - 1][j] = sin(FREQ * k * j);
        }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute(x + pos + 4);
        pos += 4 + k;
        double s = bias;
        for (int j = 0; j < NF; j++) {
            double z = (F[j] - mu[j]) / sd[j];
            if (z > 10.0) z = 10.0;
            if (z < -10.0) z = -10.0;
            s += W[j] * z;
        }
        put_rec(stdout, s > 0.0 ? 1 : 0);
    }
    return 0;
}
```