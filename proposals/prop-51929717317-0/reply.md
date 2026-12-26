```hypothesis
Family: label-featann — a small hand-crafted signal-feature set + multinomial logistic head, trained in numpy, exported as a flat float32 weight file that infer.c recomputes.

Why it should do well: the anomalies are generative and simple — an isolated ±8σ spike, a +6σ level shift, or a local frequency change on a smooth sinusoid. Per-byte tables (label-linear) must learn the sinusoid shape position-by-position from 4000 samples, which is sample-hungry. Features like max/median deviation from the window median, split-point mean contrasts, second-difference energy contrast between halves, and half-wise zero-crossing counts directly expose all three anomaly types with ~10 numbers, so a linear head on standardized features should classify them with far fewer parameters and better generalization.

Result that would show it does not: dev accuracy at or below label-linear's (i.e. the features miss the frequency-change mode or overfit noise), in which case the table model's per-position flexibility wins.
```

```python
"""label-featann: hand-crafted anomaly features + softmax regression for byte-window label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Ten features per 64-sample window (decoded value = b*8/255 - 4): deviation-from-window-median stats,
split-mean contrasts, first/second difference energies per half, zero-crossing contrast. Weights file:
int32 magic 0x31525446 ("FTR1"), F, C; float32 mu[F], sd[F], W[F][C] (feature-major), b[C].
infer.c recomputes the identical features in double and takes the argmax (first max wins)."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 0.03, 1e-3, 300, 64
SPLITS = (16, 32, 48)
F = 10
MAGIC = 0x31525446  # "FTR1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    h = d // 2
    med = np.median(X, axis=1, keepdims=True)
    r = np.abs(X - med)
    mad = np.median(r, axis=1, keepdims=True) + 1e-9
    d1 = np.abs(np.diff(X, axis=1))
    d2 = np.abs(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2])
    f = np.empty((n, F))
    f[:, 0] = r.max(1)
    f[:, 1] = r.mean(1)
    f[:, 2] = (r > 6 * mad).sum(1)
    f[:, 3] = np.abs(X[:, h:].mean(1) - X[:, :h].mean(1))
    f4 = np.zeros(n)
    for s in SPLITS:
        f4 = np.maximum(f4, np.abs(X[:, s:].mean(1) - X[:, :s].mean(1)))
    f[:, 4] = f4
    f[:, 5] = np.abs(d1[:, h:].mean(1) - d1[:, :h].mean(1))
    f[:, 6] = d2.max(1)
    f[:, 7] = r.argmax(1) / (d - 1)
    f[:, 8] = d2[:, h - 1:].mean(1) - d2[:, :h - 1].mean(1)
    sg = np.sign(X - X.mean(1, keepdims=True))
    zc = sg[:, 1:] != sg[:, :-1]
    f[:, 9] = np.abs(zc[:, h:].sum(1) - zc[:, :h].sum(1)).astype(np.float64)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    Ft = features(X)
    n = len(X)
    mu = Ft.mean(0)
    sd = Ft.std(0)
    sd[sd == 0] = 1.0
    Z = ((Ft - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P / len(yy)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featann: ./infer weights.bin in.rec N
 * Recomputes the same 10 features as train.py (see there), standardizes with stored mu/sd,
 * scores with W[F][C]+b[C], writes the argmax class byte per input record (first max wins). */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double med64(const double *x) {
    double t[64];
    memcpy(t, x, sizeof t);
    qsort(t, 64, sizeof(double), cmpd);
    return 0.5 * (t[31] + t[32]);
}

static void features(const double *x, double *f) {
    double abr[64], r[64], d1[63];
    int i;
    double m = med64(x);
    for (i = 0; i < 64; i++) r[i] = fabs(x[i] - m);
    double mad = med64(r) + 1e-9;
    double mx = 0, sum = 0, d2max = 0, d2m1 = 0, d2m2 = 0, a1 = 0, a2 = 0;
    int cnt = 0, am = 0;
    for (i = 0; i < 64; i++) {
        abr[i] = r[i];
        if (r[i] > mx) { mx = r[i]; am = i; }
        sum += r[i];
        if (r[i] > 6 * mad) cnt++;
    }
    f[0] = mx; f[1] = sum / 64.0; f[2] = (double)cnt; f[7] = (double)am / 63.0;
    double m1 = 0, m2 = 0;
    for (i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    f[3] = fabs(m2 / 32.0 - m1 / 32.0);
    double best = 0;
    int sp[3] = {16, 32, 48};
    for (int s = 0; s < 3; s++) {
        int k = sp[s];
        double a = 0, b = 0;
        for (i = 0; i < k; i++) a += x[i];
        for (i = k; i < 64; i++) b += x[i];
        double v = fabs(b / (64.0 - k) - a / k);
        if (v > best) best = v;
    }
    f[4] = best;
    for (i = 0; i < 63; i++) d1[i] = fabs(x[i + 1] - x[i]);
    for (i = 0; i < 32; i++) a1 += d1[i];
    for (i = 32; i < 63; i++) a2 += d1[i];
    f[5] = fabs(a2 / 31.0 - a1 / 32.0);
    for (i = 0; i < 62; i++) {
        double v = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        if (v > d2max) d2max = v;
        if (i < 31) d2m1 += v; else d2m2 += v;
    }
    f[6] = d2max;
    f[8] = d2m2 / 31.0 - d2m1 / 31.0;
    double gm = 0;
    for (i = 0; i < 64; i++) gm += x[i];
    gm /= 64.0;
    int z1 = 0, z2 = 0;
    for (i = 0; i < 63; i++) {
        int si = (x[i] > gm) - (x[i] < gm), sj = (x[i + 1] > gm) - (x[i + 1] < gm);
        if (si != sj) { if (i < 32) z1++; else z2++; }
    }
    f[9] = fabs((double)z2 - (double)z1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int F = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int C = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    if (magic != 0x31525446 || F != 10 || C < 2 || C > 256 ||
        nw != 12L + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[10], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64];
        for (int j = 0; j < 64; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        features(v, fv);
        int best = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += (double)W[(long)j * C + c] * ((fv[j] - (double)mu[j]) / (double)sd[j]);
            sc[c] = s;
            if (c > 0 && sc[c] > sc[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```