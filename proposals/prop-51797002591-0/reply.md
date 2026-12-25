```hypothesis
Family: label-featlog — engineered time-series features + weighted logistic regression, with all
features computed identically in numpy (train) and C (infer). Anomalies here are structured:
a spike makes one huge second difference, a level shift makes a large split-point mean
difference, and a frequency change raises mean/max |first difference|. A handful of robust
descriptive features (mean, sd, |d1| stats, |d2| stats, best split-point mean gap and its
location, plus sd-normalised ratios) should separate the three anomaly types from clean
sinusoids far better than 64 per-byte linear table weights, which must waste capacity
modelling the sinusoid itself. Result showing it does not: dev accuracy at or below the
label-linear baseline, or a train/infer feature mismatch (weights file validated for size).
Cost: ~64*small ops per item, comparable to or cheaper than the table family.
```

```python
"""label-featlog: engineered time-series features + weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: full-batch Adam, fixed seed)
Features (on decoded x = b*8/255 - 4, computed identically in infer.c):
  mu, sd, mean|d1|, max|d1|, max|d2|, mean|d2|, best split-mean gap (k=8..56), argmax k / 64,
  max|d1|/sd, max|d2|/sd, split/sd.
Weights: int32 magic 0x46455831, nf, then float32 fmu[nf], fsd[nf], w[nf], b."""
import json, struct, sys
import numpy as np

SEED, EPOCHS, LR = 1, 4000, 0.05
NF = 11


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[1]
    mu = x.mean(1)
    sd = x.std(1)
    sd = np.where(sd < 1e-9, 1e-9, sd)
    a1 = np.abs(np.diff(x, axis=1))
    a2 = np.abs(np.diff(x, 2, axis=1))
    m1, M1 = a1.mean(1), a1.max(1)
    m2, M2 = a2.mean(1), a2.max(1)
    c = np.cumsum(x, axis=1)
    tot = c[:, -1]
    ks = np.arange(8, 57)
    pre = c[:, ks - 1] / ks
    post = (tot[:, None] - c[:, ks - 1]) / (n - ks)
    sp = np.abs(pre - post)
    kb = ks[np.argmax(sp, axis=1)]
    split = sp.max(1)
    return np.column_stack([mu, sd, m1, M1, m2, M2, split, kb / float(n),
                            M1 / sd, M2 / sd, split / sd])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    fmu, fsd = F.mean(0), F.std(0)
    fsd = np.where(fsd < 1e-9, 1.0, fsd)
    Z = (F - fmu) / fsd
    n = len(y)
    # class-weighted logistic regression, full-batch Adam (deterministic)
    wpos = (n - y.sum()) / max(y.sum(), 1)
    sw = np.where(y == 1, wpos, 1.0)
    sw = sw / sw.sum() * n
    w = np.zeros(NF); b = 0.0
    m = np.zeros(NF); v = np.zeros(NF); mb = vb = 0.0
    Y = y.astype(np.float64)
    for t in range(1, EPOCHS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - Y) * sw / n
        gw = Z.T @ g
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<2i", 0x46455831, NF)
           + fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + np.array([b], np.float32).astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog infer: ./infer weights.bin in.rec N
 * Recomputes the same 11 time-series features in double, z-scores with stored stats,
 * applies logistic weights, outputs 1 byte (class 0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

#define NF 11
#define D 64

static void features(const unsigned char *b, double *F) {
    double x[D], a1v[D - 1], a2v[D - 2], sum = 0, sum2 = 0;
    for (int i = 0; i < D; i++) { x[i] = b[i] * (8.0 / 255.0) - 4.0; sum += x[i]; sum2 += x[i] * x[i]; }
    double mu = sum / D;
    double sd = sum2 / D - mu * mu; if (sd < 1e-18) sd = 1e-18; sd = sqrt(sd); if (sd < 1e-9) sd = 1e-9;
    double m1 = 0, M1 = 0, m2 = 0, M2 = 0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(x[i + 1] - x[i]); a1v[i] = a; m1 += a; if (a > M1) M1 = a; }
    m1 /= (D - 1);
    for (int i = 0; i < D - 2; i++) { double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]); a2v[i] = a; m2 += a; if (a > M2) M2 = a; }
    m2 /= (D - 2);
    double c[D]; c[0] = x[0];
    for (int i = 1; i < D; i++) c[i] = c[i - 1] + x[i];
    double split = 0; int kb = 8;
    for (int k = 8; k <= 56; k++) {
        double pre = c[k - 1] / k, post = (c[D - 1] - c[k - 1]) / (D - k);
        double g = fabs(pre - post);
        if (g > split) { split = g; kb = k; }
    }
    F[0] = mu; F[1] = sd; F[2] = m1; F[3] = M1; F[4] = m2; F[5] = M2;
    F[6] = split; F[7] = kb / 64.0; F[8] = M1 / sd; F[9] = M2 / sd; F[10] = split / sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x46455831 || nf != NF ||
        nw != 8 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fmu = (const float *)(wb + 8), *fsd = fmu + NF, *w = fsd + NF;
    float bf; memcpy(&bf, wb + 8 + 4 * 3 * NF, 4);
    double bias = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(r, F);
        double z = bias;
        for (int j = 0; j < NF; j++) z += w[j] * ((F[j] - (double)fmu[j]) / (double)fsd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```