```hypothesis
Family: label-resid — a feature-engineered linear model built for anomaly windows specifically (not a generic table/nn family).
Idea: the three injected anomaly types (point spike, level shift, frequency change) are exactly what second
differences, a best-split mean difference, and zero-crossing/half-window variance-ratio statistics expose, while a
generic per-byte linear model must learn them from raw bytes alone. Decode bytes back to samples, take raw samples +
first/second differences + 12 window statistics (201 features), standardize on train, and fit softmax logistic
regression with Adam (seed 1, deterministic). Inference is one dot product per item, so cost per item should be far
below the table-MLP families and comparable to label-linear's 64-lookup loop. Failure mode: if the dev accuracy does
not beat label-linear (or the majority floor of ~0.895), the engineered statistics do not separate the anomaly types
and the family should be dropped.
```

```python
"""label-resid: feature-engineered linear model for anomaly windows (64 quantized samples).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Decode bytes to samples, build 201 features (64 raw samples, 63 first diffs, 62 second diffs, 12 window statistics:
mean, std, max|d2|, max|d1|, mean|d1|, std(d1), max deviation from median, best-split mean gap, zero crossings of the
centered signal and of d1, range, half-window std ratio), z-score with train statistics, train softmax logistic
regression (Adam, lr 0.05, L2 1e-4, batch 64, up to 100 epochs).
weights.bin: int32 magic 0x52455331, d, C, F; float32 mu[F], inv[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.05, 1e-4, 64, 400000, 100
MAGIC = 0x52455331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(s, axis=1)
    d2 = np.diff(s, 2, axis=1)
    m = s.mean(axis=1)
    sd = s.std(axis=1)
    ab1, ab2 = np.abs(d1), np.abs(d2)
    med = np.median(s, axis=1)
    cs = np.cumsum(s, axis=1)
    idx = np.arange(8, 57)
    pre = cs[:, idx - 1] / idx
    post = (cs[:, -1:] - cs[:, idx - 1]) / (64 - idx)
    split = np.abs(pre - post).max(axis=1)
    up = s > m[:, None]
    zc = (up[:, 1:] != up[:, :-1]).sum(axis=1).astype(np.float64)
    pos1 = d1 > 0
    zc1 = (pos1[:, 1:] != pos1[:, :-1]).sum(axis=1).astype(np.float64)
    extra = np.stack([
        m, sd,
        ab2.max(axis=1), ab1.max(axis=1), ab1.mean(axis=1), d1.std(axis=1),
        np.abs(s - med[:, None]).max(axis=1),
        split, zc, zc1,
        s.max(axis=1) - s.min(axis=1),
        s[:, :32].std(axis=1) / (s[:, 32:].std(axis=1) + 1e-9),
    ], axis=1)
    return np.concatenate([s, d1, d2, extra], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n = F.shape[0]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((Z.shape[1], C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    inv = (1.0 / sd).astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, C, F.shape[1])
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reproduces the 201 window features of train.py in double, casts to float, applies the stored
 * z-score and linear weights, writes one argmax byte per input record. */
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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define D 64

static void features(const unsigned char *xb, double *f) {
    double s[D], d1[D - 1], d2[D - 2], cs[D], tmp[D];
    int o = 0, i;
    for (i = 0; i < D; i++) { s[i] = xb[i] * (8.0 / 255.0) - 4.0; f[o++] = s[i]; }
    for (i = 0; i < D - 1; i++) { d1[i] = s[i + 1] - s[i]; f[o++] = d1[i]; }
    for (i = 0; i < D - 2; i++) { d2[i] = d1[i + 1] - d1[i]; f[o++] = d2[i]; }
    double m = 0.0, v = 0.0;
    for (i = 0; i < D; i++) m += s[i];
    m /= D;
    for (i = 0; i < D; i++) v += (s[i] - m) * (s[i] - m);
    double sd = sqrt(v / D);
    double maxab2 = 0.0, maxab1 = 0.0, sumab1 = 0.0, vd1 = 0.0;
    double md1 = 0.0;
    for (i = 0; i < D - 1; i++) { double a = fabs(d1[i]); if (a > maxab1) maxab1 = a; sumab1 += a; md1 += d1[i]; }
    md1 /= (D - 1);
    for (i = 0; i < D - 1; i++) vd1 += (d1[i] - md1) * (d1[i] - md1);
    double sdd1 = sqrt(vd1 / (D - 1));
    for (i = 0; i < D - 2; i++) { double a = fabs(d2[i]); if (a > maxab2) maxab2 = a; }
    memcpy(tmp, s, sizeof(tmp));
    qsort(tmp, D, sizeof(double), cmp_d);
    double med = 0.5 * (tmp[D / 2 - 1] + tmp[D / 2]);
    double maxdev = 0.0;
    for (i = 0; i < D; i++) { double a = fabs(s[i] - med); if (a > maxdev) maxdev = a; }
    cs[0] = s[0];
    for (i = 1; i < D; i++) cs[i] = cs[i - 1] + s[i];
    double split = 0.0;
    for (int t = 8; t <= 56; t++) {
        double pre = cs[t - 1] / t;
        double post = (cs[D - 1] - cs[t - 1]) / (D - t);
        double g = fabs(pre - post);
        if (g > split) split = g;
    }
    int zc = 0, zc1 = 0;
    for (i = 1; i < D; i++) if ((s[i] > m) != (s[i - 1] > m)) zc++;
    for (i = 1; i < D - 1; i++) if ((d1[i] > 0) != (d1[i - 1] > 0)) zc1++;
    double mn = s[0], mx = s[0];
    for (i = 1; i < D; i++) { if (s[i] < mn) mn = s[i]; if (s[i] > mx) mx = s[i]; }
    double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (i = 0; i < D / 2; i++) m1 += s[i];
    for (i = D / 2; i < D; i++) m2 += s[i];
    m1 /= (D / 2); m2 /= (D - D / 2);
    for (i = 0; i < D / 2; i++) v1 += (s[i] - m1) * (s[i] - m1);
    for (i = D / 2; i < D; i++) v2 += (s[i] - m2) * (s[i] - m2);
    double sd1 = sqrt(v1 / (D / 2)), sd2 = sqrt(v2 / (D - D / 2));
    f[o++] = m; f[o++] = sd;
    f[o++] = maxab2; f[o++] = maxab1; f[o++] = sumab1 / (D - 1); f[o++] = sdd1;
    f[o++] = maxdev; f[o++] = split;
    f[o++] = (double)zc; f[o++] = (double)zc1;
    f[o++] = mx - mn; f[o++] = sd1 / (sd2 + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52455331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (d != D || C < 1 || C > 256 || F < 1 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *inv = mu + F;
    const float *W = inv + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, fv);
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            float g = (float)fv[j];
            float z = (float)((g - mu[j]) * inv[j]);
            for (int c = 0; c < C; c++) sc[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```