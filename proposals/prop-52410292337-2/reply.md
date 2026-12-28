```hypothesis
Family: label-featwin — a fixed set of 14 hand-crafted window statistics (mean, std, max deviation from mean
and from median, max/mean absolute first and second differences, zero-crossing count, max prefix-split mean
difference, and Goertzel power at k=1..5 of the decoded sinusoid), standardized, fed to a balanced-weight
logistic classifier.
Why it should do well: all three injected anomaly types produce extreme values of specific features — spikes
blow up max-deviation and max |first/second difference|, level shifts blow up the prefix-split mean difference,
and frequency changes redistribute Goertzel power across harmonics and raise the zero-crossing rate. A linear
model on raw bytes must learn these shapes through 64x256 table entries; here the nonlinear feature extraction
is done by construction, so far less data is needed and generalization to dev should be much better. The
balanced class weights match the ~10% anomaly rate without a tuned threshold.
Cost: inference is O(d) per item (two cheap passes plus 5 Goertzel dot products), comparable to or cheaper
than label-linear's 64 table lookups over W units.
Falsification: if dev accuracy of this family is not above the label-linear baseline, the hand-crafted
features miss the anomaly modes (most plausibly the frequency-change mode) and the family should be dropped.
```

```python
"""Feature-window logistic family (label-featwin) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (bytes decoded as x = b/255*8 - 4):
 0 mean, 1 std, 2 max|x-mean|, 3 max|x-median|, 4 max|d1|, 5 max|d2|, 6 mean|d1|,
 7 zero crossings of (x-mean), 8 max split-point mean difference, 9..13 Goertzel power k=1..5.
Balanced-weight L2 logistic regression, full-batch Adam. Deterministic, no RNG use at all.
weights.bin: int32 magic 0x31464541, int32 D, int32 0, int32 0; float32 mu[D], inv_sd[D], W[D], b."""
import json, math, struct, sys

import numpy as np

ITERS, LR, L2 = 800, 0.05, 1e-3
MAGIC = 0x31464541
NFREQ = 5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = X.shape
    mu = X.mean(1, keepdims=True)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    S = np.cumsum(X, axis=1)
    t = np.arange(1, d)
    m1 = S[:, :-1] / t
    m2 = (S[:, -1:] - S[:, :-1]) / (d - t)
    ang = -2j * math.pi * np.arange(d)[None, :] * np.arange(1, NFREQ + 1)[:, None] / d
    G = np.abs(X @ ang.T) ** 2 / d
    F = np.stack([
        mu[:, 0],
        X.std(1),
        np.abs(X - mu).max(1),
        np.abs(X - np.median(X, axis=1, keepdims=True)).max(1),
        np.abs(d1).max(1),
        np.abs(d2).max(1),
        np.abs(d1).mean(1),
        (np.sign(X - mu)[:, 1:] != np.sign(X - mu)[:, :-1]).sum(1).astype(np.float64),
        np.abs(m2 - m1).max(1),
    ] + [G[:, k] for k in range(NFREQ)], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, json.load(open(sys.argv[1]))["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(Xb)
    n, D = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Fs = (F - mu) / sd
    cnt1 = max(y.sum(), 1.0)
    cw = np.where(y > 0.5, n / (2.0 * cnt1), n / (2.0 * (n - cnt1)))
    W = np.zeros(D)
    b = 0.0
    mW = np.zeros(D); vW = np.zeros(D); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        z = Fs @ W + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = cw * (p - y) / n
        gW = Fs.T @ g + L2 * W
        gb = g.sum()
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, 0, 0)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featwin infer: ./infer weights.bin in.rec N
 * Recomputes the 14 window features in C (matching train.py exactly), standardizes with stored
 * mu/inv_sd, applies the logistic weight vector, and writes one class byte per record.
 * weights.bin: int32 magic 0x31464541, int32 D, 0, 0; float32 mu[D], inv_sd[D], W[D], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFREQ 5
#define MAGIC 0x31464541

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* features: 0 mean, 1 std, 2 maxdev mean, 3 maxdev median, 4 max|d1|, 5 max|d2|,
 * 6 mean|d1|, 7 zero crossings, 8 max split mean diff, 9+i goertzel power k=i+1 */
static void compute_features(const unsigned char *xb, int d, double *F, double *x, double *xs) {
    double S = 0.0, S2 = 0.0;
    for (int j = 0; j < d; j++) {
        x[j] = (double)xb[j] * (8.0 / 255.0) - 4.0;
        S += x[j]; S2 += x[j] * x[j];
    }
    double mu = S / d;
    double var = S2 / d - mu * mu;
    if (var < 0.0) var = 0.0;
    F[0] = mu;
    F[1] = sqrt(var);
    double maxdev = 0.0;
    for (int j = 0; j < d; j++) {
        double a = fabs(x[j] - mu);
        if (a > maxdev) maxdev = a;
    }
    F[2] = maxdev;
    memcpy(xs, x, sizeof(double) * d);
    qsort(xs, d, sizeof(double), cmp_double);
    double med = (d % 2) ? xs[d / 2] : 0.5 * (xs[d / 2 - 1] + xs[d / 2]);
    maxdev = 0.0;
    for (int j = 0; j < d; j++) {
        double a = fabs(x[j] - med);
        if (a > maxdev) maxdev = a;
    }
    F[3] = maxdev;
    double m1 = 0.0, m2 = 0.0, md1 = 0.0;
    for (int j = 0; j + 1 < d; j++) {
        double a = fabs(x[j + 1] - x[j]);
        if (a > md1) md1 = a;
        m1 += a;
    }
    F[4] = md1;
    F[6] = d > 1 ? m1 / (d - 1) : 0.0;
    md1 = 0.0;
    for (int j = 0; j + 2 < d; j++) {
        double a = fabs(x[j + 2] - 2.0 * x[j + 1] + x[j]);
        if (a > md1) md1 = a;
    }
    F[5] = md1;
    int zc = 0;
    for (int j = 0; j + 1 < d; j++) {
        int s0 = (x[j] > mu) - (x[j] < mu);
        int s1 = (x[j + 1] > mu) - (x[j + 1] < mu);
        if (s0 != s1) zc++;
    }
    F[7] = (double)zc;
    double best = 0.0, run = 0.0;
    for (int j = 0; j < d; j++) {
        run += x[j];
        double m_a = run / (j + 1);
        double m_b = (S - run) / (d - j - 1);
        double a = fabs(m_b - m_a);
        if (j + 1 < d && a > best) best = a;
    }
    F[8] = best;
    for (int k = 1; k <= NFREQ; k++) {
        double cs = 0.0, sn = 0.0;
        for (int j = 0; j < d; j++) {
            double th = 2.0 * M_PI * k * j / d;
            cs += x[j] * cos(th);
            sn += x[j] * sin(th);
        }
        F[8 + k] = (cs * cs + sn * sn) / d;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wraw = (float *)slurp(argv[1], &nw);
    if (nw < 16 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, D, r0, r1;
    memcpy(&magic, wraw, 4); memcpy(&D, wraw + 1, 4); memcpy(&r0, wraw + 2, 4); memcpy(&r1, wraw + 3, 4);
    (void)r0; (void)r1;
    if (magic != MAGIC || D != 9 + NFREQ || D < 1 ||
        nw != 16L + 4L * (3L * D + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = wraw + 4, *invsd = mu + D, *W = invsd + D, *bp = W + D;
    double bias = (double)*bp;
    unsigned char *inp = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * D);
    double *x = malloc(sizeof(double) * 65536);
    double *xs = malloc(sizeof(double) * 65536);
    if (!F || !x || !xs) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(inp, nx, &pos, &k);
        if (k < 3 || k > 65536) { fprintf(stderr, "item %ld length %u unsupported\n", i, k); return 3; }
        compute_features(xi, (int)k, F, x, xs);
        double score = bias;
        for (int j = 0; j < D; j++) score += (double)W[j] * (F[j] - (double)mu[j]) * (double)invsd[j];
        unsigned char cls = score > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```