```hypothesis
Family: label-fstats — handcrafted time-series statistics (mean, std, max |z|, max |diff|, half-mean gap, zero-crossing rate, mean/max |second diff|, skew, kurtosis) fed to a class-weighted logistic regression.
Why: the three anomaly types map directly onto these statistics — spikes dominate max|z|/max|diff|, level shifts dominate the half-mean gap, frequency changes dominate zero-crossing rate and second-difference energy. A linear model on these few, well-scaled features should beat label-linear, which must learn the same shape facts from 64 raw byte tables with 4000 examples.
Cost: ~10 features over 64 bytes per item, no tables — far fewer multiply-adds than the 64×256 table lookups of label-linear, so per-item ns should drop substantially.
Falsification: if dev accuracy of fstats ≤ label-linear's, the statistics miss the anomaly signatures (e.g. quantization noise swamps them) and the family should be dropped.
```

```python
"""label-fstats: handcrafted window statistics + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG use)
Weights: int32 magic 0x46535431, d, F, C; then float32 mean[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

EPOCHS, LR = 3000, 0.05


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = (X.astype(np.float64) - 127.5) / 31.875
    n, d = y.shape
    mu = y.mean(1, keepdims=True)
    yc = y - mu
    std = np.sqrt((yc ** 2).mean(1)) + 1e-9
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    h = d // 2
    zc = (np.diff(np.sign(yc), axis=1) != 0).mean(1)
    return np.column_stack([
        mu[:, 0],
        std,
        np.abs(yc).max(1),
        np.abs(d1).max(1),
        y[:, :h].mean(1) - y[:, d - h:].mean(1),
        zc,
        np.abs(d2).mean(1),
        np.abs(d2).max(1),
        (yc ** 3).mean(1) / std ** 3,
        (yc ** 4).mean(1) / std ** 4,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mean, sd = F.mean(0), F.std(0) + 1e-9
    F = (F - mean) / sd
    F = np.column_stack([F, np.ones(len(F))])  # bias column
    n, k = F.shape
    # class-weighted logistic regression, full-batch Adam (deterministic)
    w1 = n / (2.0 * max(1, (y == 1).sum()))
    w0 = n / (2.0 * max(1, (y == 0).sum()))
    cw = np.where(y == 1, w1, w0)
    W = np.zeros((k, C))
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    Y = np.eye(C)[y]
    for t in range(1, EPOCHS + 1):
        S = F @ W
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = ((P - Y) * cw[:, None]).T @ F / n
        m = 0.9 * m + 0.1 * G
        v = 0.999 * v + 0.001 * G * G
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    Wf, b = W[:-1].T, W[-1]
    out = struct.pack("<4i", 0x46535431, d, k - 1, C)
    out += mean.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fstats: window statistics + logistic regression. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x46535431, d, F, C; float32 mean[F], sd[F], W[F][C], b[C]. */
#include <math.h>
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

#define NF 10

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46535431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (F != NF || C < 1 || C > 256 || d < 3 ||
        nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mean = (const float *)(hd + 4), *sd = mean + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[512], f[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mu = 0;
        for (int j = 0; j < d; j++) { y[j] = ((double)xi[j] - 127.5) / 31.875; mu += y[j]; }
        mu /= d;
        double var = 0, a1 = 0, a3 = 0, a4 = 0, ad1 = 0, mad1 = 0, ad2 = 0, mad2 = 0, zc = 0;
        int h = d / 2; double mh = 0, mt = 0;
        for (int j = 0; j < d; j++) {
            double c = y[j] - mu; var += c * c; a3 += c * c * c; a4 += c * c * c * c;
            if (j < h) mh += y[j];
            if (j >= d - h) mt += y[j];
            if (j + 1 < d) {
                double g = y[j + 1] - y[j]; double ag = fabs(g); ad1 += ag; if (ag > mad1) mad1 = ag;
                if (j > 0 && ((y[j] > mu) != (y[j + 1] > mu))) zc += 1;
            }
        }
        for (int j = 1; j + 1 < d; j++) {
            double g = y[j + 1] - 2 * y[j] + y[j - 1]; double ag = fabs(g);
            ad2 += ag; if (ag > mad2) mad2 = ag;
        }
        double sdv = sqrt(var / d) + 1e-9;
        int dn1 = d - 1 > 0 ? d - 1 : 1, dn2 = d - 2 > 0 ? d - 2 : 1;
        f[0] = mu;
        f[1] = sdv;
        f[2] = fabs(y[0] - mu);
        for (int j = 0; j < d; j++) { double a = fabs(y[j] - mu); if (a > f[2]) f[2] = a; }
        f[3] = mad1;
        f[4] = mh / h - mt / h;
        f[5] = zc / dn1;
        f[6] = ad2 / dn2;
        f[7] = mad2;
        f[8] = (a3 / d) / (sdv * sdv * sdv);
        f[9] = (a4 / d) / (sdv * sdv * sdv * sdv);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - mean[j]) / sd[j];
            for (int c = 0; c < C; c++) s[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```