```hypothesis
Family: label-anofeat — a hand-crafted residual-feature scorer for anomaly windows.
Idea: anomaly types (spike, level shift, frequency change) are defined relative to the clean sinusoid, so estimate the per-position mean/std of normal windows from label-0 training data, z-score each window into a residual curve, and compute 8 interpretable features (max |residual|, max 4/8-sample block mean, best half-split mean shift, first/second difference energy and extremes). A small L2 logistic regression on these standardized features should separate the three anomaly modes far better than a per-byte linear table, which cannot express cross-position comparisons at all.
If dev accuracy does not beat label-linear (or cost per item is not lower, since inference is ~8 features + 64 subtractions with no 16k-entry table walk), the hypothesis is wrong.
```

```python
"""label-anofeat: residual-feature logistic scorer for fixed-length anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1)
Per-position mean/std from label-0 training windows -> residual curve r=(x-mu)/sd.
8 features: max|r|, max|mean of 8-block|, max|mean of 4-block|, max split mean shift (16/32/48),
rms(diff r), rms(r), max|diff r|, max|2nd diff r|. Standardized logistic regression, L2, full-batch GD.
Weights: magic "ANO1", int32 d, nfeat; float32 mu[d], isd[d], fm[nf], fs[nf], w[nf], b."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 2.0, 0.05
SPLITS = (16, 32, 48)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(R):
    n = R.shape[0]
    F = np.empty((n, 8), dtype=np.float64)
    F[:, 0] = np.abs(R).max(axis=1)
    F[:, 1] = np.abs(R.reshape(n, 8, 8).mean(axis=2)).max(axis=1)
    F[:, 2] = np.abs(R.reshape(n, 16, 4).mean(axis=2)).max(axis=1)
    cs = np.hstack([np.zeros((n, 1)), R]).cumsum(axis=1)
    def m(s, e):
        return (cs[:, e] - cs[:, s]) / (e - s)
    F[:, 3] = np.max(np.stack([np.abs(m(0, s) - m(s, R.shape[1])) for s in SPLITS]), axis=0)
    d1 = np.diff(R, axis=1)
    F[:, 4] = np.sqrt((d1 ** 2).mean(axis=1))
    F[:, 5] = np.sqrt((R ** 2).mean(axis=1))
    F[:, 6] = np.abs(d1).max(axis=1)
    d2 = d1[:, 1:] - d1[:, :-1]
    F[:, 7] = np.abs(d2).max(axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0  # undo the card's (x+4)/8*255 quantization
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)  # fixed seed; nothing random is actually drawn

    normal = X[y == 0]
    mu = normal.mean(axis=0)
    sd = normal.std(axis=0)
    sd[sd < 1e-6] = 1.0
    R = (X - mu) / sd

    F = feats(R)
    fm = F.mean(axis=0)
    fs = F.std(axis=0)
    fs[fs < 1e-9] = 1.0
    Z = np.hstack([(F - fm) / fs, np.ones((n, 1))])
    w = np.zeros(Z.shape[1])
    nf = F.shape[1]
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / n
        g[:nf] += L2 * w[:nf]
        w -= LR * g

    out = struct.pack("<4s2i", b"ANO1", d, nf)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += fm.astype("<f4").tobytes()
    out += fs.astype("<f4").tobytes()
    out += w[:nf].astype("<f4").tobytes()
    out += np.array([w[nf]], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Weights: magic "ANO1", int32 d, nf; float32 mu[d], isd[d], fm[nf], fs[nf], w[nf], b.
 * Output record: one byte, 1 if logistic score > 0 else 0. */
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

static double r_[512];
static double f_[32];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "ANO1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, nf;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (d < 1 || d > 512 || nf < 1 || nf > 31 ||
        nw != 12L + 4L * (2L * d + 3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *isd = mu + d, *fm = isd + d;
    const float *fs = fm + nf, *w = fs + nf, *bp = w + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) r_[j] = ((double)xi[j] * (8.0 / 255.0) - 4.0 - mu[j]) * isd[j];
        double maxr = 0.0;
        for (int j = 0; j < d; j++) if (fabs(r_[j]) > maxr) maxr = fabs(r_[j]);
        f_[0] = maxr;
        double b8 = 0.0, b4 = 0.0;
        for (int s = 0; s < d; s += 8) {
            double m = 0.0; for (int j = s; j < s + 8; j++) m += r_[j]; m /= 8.0;
            if (fabs(m) > b8) b8 = fabs(m);
        }
        for (int s = 0; s < d; s += 4) {
            double m = 0.0; for (int j = s; j < s + 4; j++) m += r_[j]; m /= 4.0;
            if (fabs(m) > b4) b4 = fabs(m);
        }
        f_[1] = b8; f_[2] = b4;
        double split = 0.0;
        const int sp[3] = {16, 32, 48};
        for (int t = 0; t < 3; t++) {
            int s = sp[t], e = d - s;
            if (s > 0 && e > 0) {
                double a = 0.0, c = 0.0;
                for (int j = 0; j < s; j++) a += r_[j];
                for (int j = s; j < d; j++) c += r_[j];
                double v = fabs(a / s - c / e);
                if (v > split) split = v;
            }
        }
        f_[3] = split;
        double sd1 = 0.0, sd1m = 0.0;
        for (int j = 1; j < d; j++) {
            double dv = r_[j] - r_[j - 1];
            sd1 += dv * dv;
            if (fabs(dv) > sd1m) sd1m = fabs(dv);
        }
        f_[4] = sqrt(sd1 / (d - 1));
        double sr = 0.0;
        for (int j = 0; j < d; j++) sr += r_[j] * r_[j];
        f_[5] = sqrt(sr / d);
        f_[6] = sd1m;
        double sd2m = 0.0;
        for (int j = 2; j < d; j++) {
            double dv = (r_[j] - r_[j - 1]) - (r_[j - 1] - r_[j - 2]);
            if (fabs(dv) > sd2m) sd2m = fabs(dv);
        }
        f_[7] = sd2m;
        double z = bp[0];
        for (int t = 0; t < nf; t++) z += w[t] * (f_[t] - fm[t]) / fs[t];
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```