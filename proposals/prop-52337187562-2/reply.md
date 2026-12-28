```hypothesis
Family "anom-gofeat": fixed temporal-anomaly features + multinomial logistic regression.
The anomalies are mechanical: a spike shows up as max |first/second difference| and median-filter residual; a level
shift shows up as the first-half/second-half mean gap and windowed-std ratio; a frequency change shows up as
Hanning-windowed Goertzel magnitudes (m2/m1, max harmonic ratio). A linear model on ~20 such features should be
near the ceiling for this generator, at a few thousand instructions per item (all features are O(d) or 8 dot
products of length 64), far below label-linear's per-item cost while beating its accuracy (which must learn the
same structure implicitly through per-byte tables). Failure signature: dev accuracy at or below the label-linear
/ majority floor, which would mean the handcrafted features miss one anomaly type or the Python/C feature
computations diverge.
```

```python
"""anom-gofeat: handcrafted temporal anomaly features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64, computed identically in infer.c): mean, std, half-mean gap, max|d1|, max|d2|, mean|d1|,
std d1, max median-filter-5 residual, Hanning Goertzel magnitudes k=1..8, m2/m1, max_{k=2..6} mk/m1,
max-window-std / global-std - 1, count(|d1|>4)/63. Standardized, Adam lr 3e-2, L2 1e-3, batch 64.
Weights: int32 magic 0x414C5231, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-3, 64, 1200000, 400
MAGIC = 0x414C5231


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    f = [v.mean(1), v.std(1), v[:, :32].mean(1) - v[:, 32:].mean(1),
         np.abs(d1).max(1), np.abs(d2).max(1), np.abs(d1).mean(1), d1.std(1)]
    win5 = np.stack([v[:, 0:60], v[:, 1:61], v[:, 2:62], v[:, 3:63], v[:, 4:64]], axis=2)
    med = np.median(win5, axis=2)
    f.append(np.abs(v[:, 2:62] - med).max(1))
    t = np.arange(64)
    wv = v * (0.5 - 0.5 * np.cos(2.0 * np.pi * t / 63.0))
    mags = []
    for k in range(1, 9):
        ang = 2.0 * np.pi * k * t / 64.0
        mags.append(np.hypot((wv * np.cos(ang)).sum(1), (wv * np.sin(ang)).sum(1)) / 32.0)
    f.extend(mags)
    m1 = np.maximum(mags[0], 1e-9)
    f.append(mags[1] / m1)
    f.append(np.stack([mags[k] / m1 for k in range(1, 6)]).max(0))
    ls = np.stack([v[:, 8 * i:8 * (i + 1)].std(1) for i in range(8)], axis=1)
    f.append(ls.max(1) / (f[1] + 1e-9) - 1.0)
    f.append((np.abs(d1) > 4.0).sum(1) / 63.0)
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(((W, gW), (b, gb))):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anom-gofeat: ./infer weights.bin in.rec N
 * Recomputes the same 20 float64 features as train.py, standardizes, linear scores, argmax (first max wins).
 * Weights: int32 magic 0x414C5231, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C]. Output: 1 byte per item. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 20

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

static void med5(const double *w, double *out) { /* w points at v[i-2], median of 5, insertion sort */
    double a[5];
    for (int i = 0; i < 5; i++) { a[i] = w[i]; int j = i; while (j > 0 && a[j - 1] > a[j]) { double t = a[j]; a[j] = a[j - 1]; a[j - 1] = t; j--; } }
    *out = a[2];
}

static void features(const unsigned char *x, double *F) {
    double v[64], d1[63], d2[62];
    for (int i = 0; i < 64; i++) v[i] = (double)x[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += v[i];
    mean /= 64.0;
    double ms = 0.0;
    for (int i = 0; i < 64; i++) ms += (v[i] - mean) * (v[i] - mean);
    double sd = sqrt(ms / 64.0);
    F[0] = mean; F[1] = sd;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 32; i++) { m1 += v[i]; m2 += v[i + 32]; }
    F[2] = m1 / 32.0 - m2 / 32.0;
    double maxa1 = 0.0, maxa2 = 0.0, sa1 = 0.0, sa2 = 0.0, s1 = 0.0;
    for (int i = 0; i < 63; i++) {
        d1[i] = v[i + 1] - v[i];
        double a = fabs(d1[i]);
        if (a > maxa1) maxa1 = a;
        sa1 += a; s1 += d1[i] * d1[i];
    }
    for (int i = 0; i < 62; i++) {
        d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
        double a = fabs(d2[i]);
        if (a > maxa2) maxa2 = a;
    }
    F[3] = maxa1; F[4] = maxa2;
    F[5] = sa1 / 63.0;
    double dm = s1 / 63.0 - (sa1 / 63.0) * (sa1 / 63.0);
    F[6] = dm > 0.0 ? sqrt(dm) : 0.0;
    double mres = 0.0;
    for (int i = 2; i <= 61; i++) {
        double m; med5(&v[i - 2], &m);
        double a = fabs(v[i] - m);
        if (a > mres) mres = a;
    }
    F[7] = mres;
    double wv[64], mags[8];
    for (int i = 0; i < 64; i++) wv[i] = v[i] * (0.5 - 0.5 * cos(2.0 * M_PI * i / 63.0));
    for (int k = 1; k <= 8; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < 64; i++) {
            double ang = 2.0 * M_PI * k * i / 64.0;
            re += wv[i] * cos(ang); im += wv[i] * sin(ang);
        }
        mags[k - 1] = sqrt(re * re + im * im) / 32.0;
    }
    for (int k = 0; k < 8; k++) F[8 + k] = mags[k];
    double m1g = mags[0] > 1e-9 ? mags[0] : 1e-9;
    F[16] = mags[1] / m1g;
    double mr = 0.0;
    for (int k = 1; k <= 5; k++) { double r = mags[k] / m1g; if (r > mr) mr = r; }
    F[17] = mr;
    double lmax = 0.0;
    for (int w = 0; w < 8; w++) {
        double lm = 0.0, ls = 0.0;
        for (int i = 0; i < 8; i++) lm += v[w * 8 + i];
        lm /= 8.0;
        for (int i = 0; i < 8; i++) ls += (v[w * 8 + i] - lm) * (v[w * 8 + i] - lm);
        double l = sqrt(ls / 8.0);
        if (l > lmax) lmax = l;
    }
    F[18] = lmax / (sd + 1e-9) - 1.0;
    int cnt = 0;
    for (int i = 0; i < 63; i++) if (fabs(d1[i]) > 4.0) cnt++;
    F[19] = (double)cnt / 63.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)(wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24);
    int nf = (int)(wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24);
    int C = (int)(wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24);
    if (magic != 0x414C5231 || nf != MAXF || nf < 1 || nf > 4096 || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[MAXF], s[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < nf; j++) {
            double z = ((double)F[j] - (double)mu[j]) / (double)sd[j];
            for (int c = 0; c < C; c++) s[c] += (double)W[(long)j * C + c] * z;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```