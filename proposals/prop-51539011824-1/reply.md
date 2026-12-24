```hypothesis
Family: label-dft-lr — a "structured-feature linear" family for the anomaly task. Instead of per-byte
lookup tables, it extracts 16 physics-motivated features per 64-sample window (mean, std, half-mean
difference for level shifts, max deviation from the global/local mean for spikes, log DFT magnitudes at
bins 1..8, high-frequency energy, spectral centroid, and mean absolute first difference for frequency
changes), standardizes them with training statistics, and trains a class-weighted logistic regression.
Rationale: the three anomaly types each map to an explicit feature (spike -> f3/f4, level shift -> f2,
frequency change -> f5..f15), so a linear model on these features should separate classes far better
than per-byte tables, which must learn time-global patterns indirectly. All features are computed
identically (double precision, same formulas) in train.py and infer.c, so the trained boundary is
exactly reproduced at inference. Failure mode: if anomalies are not captured by these summary
statistics (e.g. arbitrary-position spikes the max-residual features miss), dev accuracy will fall to
or below the label-linear baseline; that result would falsify the hypothesis.
```

```python
"""label-dft-lr: structured DFT/shape features + class-weighted logistic regression for the
anomaly task (64-sample ordinal windows). Deterministic: no RNG, closed-form standardization,
full-batch Adam with fixed steps.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format: int32 magic 0x31464441 ("ADFL"), int32 nf, int32 C; float32 mu[nf], sd[nf],
float32 W[nf*C] (class-major), float32 b[C]. Feature definitions are duplicated exactly in infer.c."""
import json, struct, sys

import numpy as np

NF = 16
MAGIC = 0x31464441
STEPS, LR, L2 = 4000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n,64) uint8 -> (n,NF) float64. Must match infer.c feature-for-feature."""
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    t = np.arange(64.0)
    f = np.empty((n, NF))
    f[:, 0] = x.mean(1)
    f[:, 1] = x.std(1)
    f[:, 2] = x[:, 32:].mean(1) - x[:, :32].mean(1)
    f[:, 3] = np.abs(x - x.mean(1, keepdims=True)).max(1)
    m = np.empty_like(x)
    for i in range(64):
        lo, hi = max(0, i - 2), min(64, i + 3)
        m[:, i] = x[:, lo:hi].mean(1)
    f[:, 4] = np.abs(x - m).max(1)
    for j, k in enumerate(range(1, 9)):
        c = np.cos(2.0 * np.pi * k * t / 64.0)
        s = np.sin(2.0 * np.pi * k * t / 64.0)
        f[:, 5 + j] = np.log(1e-9 + np.hypot(x @ c, x @ s))
    acc = np.zeros(n)
    num = np.zeros(n)
    den = np.zeros(n)
    for k in range(1, 32):
        c = np.cos(2.0 * np.pi * k * t / 64.0)
        s = np.sin(2.0 * np.pi * k * t / 64.0)
        mag = np.hypot(x @ c, x @ s)
        if k >= 9:
            acc += mag * mag
        num += k * mag
        den += mag
    f[:, 13] = np.log(1e-9 + np.sqrt(acc))
    f[:, 14] = num / (den + 1e-9)
    f[:, 15] = np.abs(np.diff(x, axis=1)).mean(1)
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    npos = max(1, int((y == 1).sum()))
    nneg = max(1, int((y == 0).sum()))
    wts = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    W = np.zeros((NF, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        P *= wts[:, None]
        P /= wts.sum()
        gW = Z.T @ P + L2 * W
        gb = P.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, NF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dft-lr inference: ./infer weights.bin in.rec N
 * Recomputes the 16 structured features exactly as train.py (double precision), standardizes with
 * stored mu/sd, scores two classes linearly, outputs argmax (first max wins). Weights are validated. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 16
#define MAGIC 0x31464441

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

static double ct[64], st[64]; /* ct[k*64+t] = cos(2*pi*k*t/64), st likewise */

static void init_tables(void) {
    for (int k = 0; k < 64; k++)
        for (int t = 0; t < 64; t++) {
            double a = 2.0 * M_PI * (double)k * (double)t / 64.0;
            ct[k * 64 + t] = cos(a);
            st[k * 64 + t] = sin(a);
        }
}

static void features(const unsigned char *xb, double *f) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double var = 0.0, m1 = 0.0, m2 = 0.0, dev = 0.0;
    for (int i = 0; i < 32; i++) m1 += x[i];
    m1 /= 32.0;
    for (int i = 32; i < 64; i++) m2 += x[i];
    m2 /= 32.0;
    for (int i = 0; i < 64; i++) {
        double d = x[i] - mean;
        var += d * d;
        if (fabs(d) > dev) dev = fabs(d);
    }
    f[0] = mean;
    f[1] = sqrt(var / 64.0);
    f[2] = m2 - m1;
    f[3] = dev;
    double mdev = 0.0;
    for (int i = 0; i < 64; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > 64 ? 64 : i + 3;
        double m = 0.0;
        for (int j = lo; j < hi; j++) m += x[j];
        m /= (double)(hi - lo);
        if (fabs(x[i] - m) > mdev) mdev = fabs(x[i] - m);
    }
    f[4] = mdev;
    double acc = 0.0, num = 0.0, den = 0.0;
    for (int k = 1; k < 32; k++) {
        double re = 0.0, im = 0.0;
        for (int t = 0; t < 64; t++) { re += x[t] * ct[k * 64 + t]; im += x[t] * st[k * 64 + t]; }
        double mag = sqrt(re * re + im * im);
        if (k <= 8) f[5 + k - 1] = log(1e-9 + mag);
        if (k >= 9) acc += mag * mag;
        num += (double)k * mag;
        den += mag;
    }
    f[13] = log(1e-9 + sqrt(acc));
    f[14] = num / (den + 1e-9);
    double dif = 0.0;
    for (int i = 0; i < 63; i++) dif += fabs(x[i + 1] - x[i]);
    f[15] = dif / 63.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t nfw = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (magic != MAGIC || nfw != NF || C != 2 ||
        nw != 12L + 4L * (2 * NF + (long)NF * C + C)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + NF;
    const float *W = sd + NF;      /* [C][NF] class-major */
    const float *b = W + (long)NF * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], s[2];
    init_tables();
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            s[c] = b[c];
            for (int j = 0; j < NF; j++) {
                double d = sd[j] > 1e-12f ? sd[j] : 1e-12f;
                s[c] += W[(long)c * NF + j] * ((f[j] - mu[j]) / d);
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```