```hypothesis
Family: label-featanom — a logistic classifier over 13 handcrafted signal features (max |second difference|,
first-difference span, first-half minus second-half mean, line-fit residual max/std, and |DCT-II| coefficients 1..8),
computed identically in Python (train) and C (infer).
Why: label-linear must learn time/edge structure from raw byte tables, but the three anomaly types have direct
statistics: spikes give huge second differences, level shifts give a half-mean offset and a line-fit outlier, and
frequency changes reshape the DCT spectrum. A linear model on these features should separate the classes with far
fewer effective parameters, beating label-linear on dev accuracy at lower per-item cost (13 dot products vs 64 table
lookups over C classes).
Falsification: if dev accuracy of featanom is below the label-linear baseline (or its accuracy ties while costing
more per item than label-linear's table lookup), the feature set does not capture the injected anomalies better
than raw bytes and the family should be dropped.
```

```python
"""label-featanom: logistic regression over handcrafted anomaly features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (computed in decoded units x = b*8/255 - 4, matching the card's (x+4)/8*255 quantization):
  f1 max|second difference|            (spike detector)
  f2 span of first differences         (spike / sharp-transition detector)
  f3 mean(x[:32]) - mean(x[32:])       (level shift detector)
  f4 max |x - line fit|                (outlier after trend removal)
  f5 std of line-fit residual          (roughness)
  f6..f13 |DCT-II| k=1..8              (spectral shape; frequency change)
Standardized on train, softmax/CE trained with Adam (seed 1). Weights file:
int32 magic 0x46454131, int32 F, int32 C, then float64 Weff[C][F] and float64 beff[C]
so infer computes scores = f @ Weff + beff directly."""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

MAGIC = 0x46454131
D, K = 64, 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 400000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    f1 = np.abs(d2).max(axis=1)
    f2 = d1.max(axis=1) - d1.min(axis=1)
    f3 = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    t = (np.arange(D, dtype=np.float64) / (D - 1.0)) * 2.0 - 1.0
    sXX = float((t * t).sum())
    slope = (x @ t) / sXX
    inter = x.mean(axis=1)
    resid = x - inter[:, None] - slope[:, None] * t[None, :]
    f4 = np.abs(resid).max(axis=1)
    f5 = resid.std(axis=1)
    j = np.arange(D, dtype=np.float64)
    cosT = np.cos(np.outer(np.arange(1, K + 1, dtype=np.float64), math.pi * (2.0 * j + 1.0) / (2.0 * D)))
    dct = (x * math.sqrt(2.0 / D)) @ cosT.T
    return np.concatenate([f1[:, None], f2[:, None], f3[:, None], f4[:, None], f5[:, None], np.abs(dct)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    Fmat = features(X)
    F = Fmat.shape[1]
    mu, sd = Fmat.mean(0), Fmat.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fmat - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    Weff = W / sd[:, None]
    beff = b - (mu / sd) @ W
    out = struct.pack("<3i", MAGIC, F, C) + Weff.astype("<f8").tobytes() + beff.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom infer: ./infer weights.bin in.rec N
 * Recomputes the 13 handcrafted features per 64-byte window (identical formulas to train.py, double precision)
 * and emits the argmax class as a 1-byte record. Weights file: int32 magic 0x46454131, int32 F, int32 C,
 * float64 Weff[C][F], float64 beff[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x46454131
#define D 64
#define K 8
#define NF (5 + K)

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static double tvec[D], cosT[K][D];
static void init_tables(void) {
    for (int j = 0; j < D; j++) tvec[j] = ((double)j / (D - 1.0)) * 2.0 - 1.0;
    for (int k = 0; k < K; k++)
        for (int j = 0; j < D; j++)
            cosT[k][j] = cos(M_PI * (2.0 * j + 1.0) / (2.0 * D));
}

static void features(const unsigned char *xi, double *f) {
    double x[D], d1[D - 1];
    for (int j = 0; j < D; j++) x[j] = xi[j] * (8.0 / 255.0) - 4.0;
    double d2max = 0.0, d1min = 0.0, d1maxv = 0.0;
    for (int j = 0; j < D - 1; j++) {
        d1[j] = x[j + 1] - x[j];
        if (j == 0) { d1min = d1maxv = d1[0]; }
        else { if (d1[j] < d1min) d1min = d1[j]; if (d1[j] > d1maxv) d1maxv = d1[j]; }
    }
    for (int j = 0; j < D - 2; j++) {
        double a = fabs(d1[j + 1] - d1[j]);
        if (a > d2max) d2max = a;
    }
    f[0] = d2max;
    f[1] = d1maxv - d1min;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < 32; j++) { m1 += x[j]; m2 += x[j + 32]; }
    f[2] = m1 / 32.0 - m2 / 32.0;
    double sXX = 0.0, sx = 0.0, stx = 0.0, sum = 0.0;
    for (int j = 0; j < D; j++) { sXX += tvec[j] * tvec[j]; sx += x[j]; stx += tvec[j] * x[j]; }
    double inter = sx / D, slope = stx / sXX;
    double rmax = 0.0, ss = 0.0;
    for (int j = 0; j < D; j++) {
        double r = x[j] - inter - slope * tvec[j];
        if (fabs(r) > rmax) rmax = fabs(r);
        ss += r * r;
    }
    f[3] = rmax;
    f[4] = sqrt(ss / D);
    for (int k = 0; k < K; k++) {
        double c = 0.0;
        for (int j = 0; j < D; j++) c += x[j] * cosT[k][j];
        f[5 + k] = fabs(c * sqrt(2.0 / D));
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F < 1 || F > 4096 || C < 1 || C > 256 || nw != 12L + 8L * (long)C * (F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *Weff = (const double *)(wb + 12), *beff = Weff + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_tables();
    double f[NF], sc[256];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(x + pos + 4, f);
        pos += 4 + k;
        int best = 0;
        for (int c = 0; c < C; c++) {
            double s = beff[c];
            const double *w = Weff + (long)c * F;
            for (int j = 0; j < F; j++) s += f[j] * w[j];
            sc[c] = s;
            if (c > 0 && sc[c] > sc[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```