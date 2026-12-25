```hypothesis
Family: label-anofeat — a small hand-crafted feature extractor for 64-sample windows (means/stds of each half, half-mean difference = level shift, largest deviations from the window median = spike, mean absolute first differences per half = frequency/roughness change) followed by a balanced class-weighted logistic regression trained on the train split.

Why it should do well: the three injected anomaly types (spike, level shift, frequency change) map directly onto these statistics, so a 13-parameter linear model on informative features should beat label-linear, which must discover them from 64 raw bytes with a table-based model. Feature extraction is O(d) per item in C, so per-item cost is similar to or lower than the table family.

Failure mode: if the checker's anomalies are subtle enough that these statistics don't separate classes (dev accuracy <= label-linear's), the hypothesis is refuted.
```

```python
"""label-anofeat: hand-crafted anomaly statistics + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (on raw byte values as floats, window length d=64, half h=d/2):
  mean(all), std(all), mean(h1), mean(h2), mean(h2)-mean(h1), std(h1), std(h2),
  top1|x-median|/(1+std), top2|x-median|/(1+std), mean|diff|(h1), mean|diff|(h2), mean|diff|(h2)-mean|diff|(h1)
Weights: int32 magic 0x414E4631 ("ANF1"), nfeat F, C, then float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys
import numpy as np

SEED, EPOCHS, LR, L2 = 1, 600, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64)
    n, d = x.shape
    h = d // 2
    m_all = x.mean(1)
    s_all = x.std(1) + 1e-9
    m1, m2 = x[:, :h].mean(1), x[:, h:].mean(1)
    s1 = x[:, :h].std(1) + 1e-9
    s2 = x[:, h:].std(1) + 1e-9
    med = np.median(x, axis=1, keepdims=True)
    dev = np.sort(np.abs(x - med), axis=1)
    r1 = dev[:, -1] / (1.0 + s_all)
    r2 = dev[:, -2] / (1.0 + s_all)
    dif = np.abs(np.diff(x, axis=1))
    d1 = dif[:, :h - 1].mean(1)
    d2 = dif[:, h:].mean(1)
    return np.stack([m_all, s_all, m1, m2, m2 - m1, s1, s2, r1, r2, d1, d2, d2 - d1], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    npos = max(1, int((y == 1).sum()))
    wpos = n / (2.0 * npos)
    wneg = n / (2.0 * (n - npos))
    w = (y == 1).astype(np.float64) * wpos + (y == 0).astype(np.float64) * wneg
    W = np.zeros((Z.shape[1], C))
    b = np.zeros(C)
    rng = np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        P *= w[:, None]
        gW = Z.T @ P / n + L2 * W
        gb = P.sum(0) / n
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<4i", 0x414E4631, Z.shape[1], C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — feature stats + linear scores, argmax class (first max wins).
 * Weights: int32 magic 0x414E4631, nfeat F, C, d; float32 mu[F], sd[F], W[F][C], b[C]. */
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

/* comparison for sorting absolute deviations (descending via qsort later) */
static int cmp_desc(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) - (x > y);
}

static void compute_features(const unsigned char *xi, int d, double *F) {
    int h = d / 2, nd = d - 1;
    double sum = 0, sum1 = 0, sum2 = 0;
    for (int j = 0; j < d; j++) {
        double v = xi[j];
        sum += v;
        if (j < h) sum1 += v; else sum2 += v;
    }
    double m_all = sum / d, m1 = sum1 / h, m2 = sum2 / h;
    double v1 = 0, v2 = 0, va = 0;
    for (int j = 0; j < d; j++) {
        double v = xi[j], da = v - m_all;
        va += da * da;
        if (j < h) { double e = v - m1; v1 += e * e; }
        else { double e = v - m2; v2 += e * e; }
    }
    double s_all = sqrt(va / d) + 1e-9;
    double s1 = sqrt(v1 / h) + 1e-9, s2 = sqrt(v2 / h) + 1e-9;
    /* median of raw bytes */
    unsigned char tmp[1024];
    memcpy(tmp, xi, (size_t)d);
    for (int a = 1; a < d; a++) { unsigned char k2 = tmp[a]; int b2 = a - 1;
        while (b2 >= 0 && tmp[b2] > k2) { tmp[b2 + 1] = tmp[b2]; b2--; }
        tmp[b2 + 1] = k2; }
    double med = d % 2 ? tmp[d / 2] : 0.5 * (tmp[d / 2 - 1] + tmp[d / 2]);
    double dev[1024];
    for (int j = 0; j < d; j++) dev[j] = fabs((double)xi[j] - med);
    qsort(dev, (size_t)d, sizeof(double), cmp_desc);
    double d1s = 0, d2s = 0;
    for (int j = 0; j < nd; j++) {
        double a2 = fabs((double)xi[j + 1] - (double)xi[j]);
        if (j < h - 1) d1s += a2; else if (j >= h) d2s += a2;
    }
    double d1 = d1s / (h - 1), d2 = d2s / (d - h - 1);
    int f = 0;
    F[f++] = m_all; F[f++] = s_all; F[f++] = m1; F[f++] = m2;
    F[f++] = m2 - m1; F[f++] = s1; F[f++] = s2;
    F[f++] = dev[0] / (1.0 + s_all); F[f++] = dev[1] / (1.0 + s_all);
    F[f++] = d1; F[f++] = d2; F[f++] = d2 - d1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F < 1 || F > 256 || C < 1 || C > 256 || d < 4 || d > 1024 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * (size_t)F);
    double *s = malloc(sizeof(double) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d, fv);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (fv[j] - (double)mu[j]) / (double)sd[j];
            for (int c = 0; c < C; c++) s[c] += z * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```