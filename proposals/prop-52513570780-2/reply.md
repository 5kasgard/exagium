```hypothesis
Family: label-anofeat — handcrafted anomaly-statistic features + a small logistic head (not a byte-table, not GBDT/kNN/n-gram).
Each 64-sample window is z-scored, then reduced to 8 statistics designed for the three injected anomaly types:
max |second difference| and count of |d2|>3 (spikes), max|z| and two half-window mean shifts (level shifts),
lag-1 autocorrelation, std of first differences, and max|d1| (frequency changes). A deterministic Adam-trained
logistic model on these features should separate the 10% anomalous windows far better than a linear model on
raw byte tables, because the anomalies are defined by local-statistic deviations, not by absolute sample values
(phase/amplitude of the carrier sinusoid vary). A linear table must spread capacity over 64x256 byte weights;
this uses 8 informative directions. Failure mode: if anomalies are only detectable via joint patterns the
statistics miss (e.g. subtle phase distortion), dev accuracy will not beat label-linear; a matched-or-better
dev accuracy at ~8 float ops of scoring per window (vs 64 table lookups) still satisfies the cost goal.
```

```python
"""label-anofeat: anomaly-statistic features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per window: bytes -> values (x/255*8-4), z-score the window, then 8 statistics:
  f0 max|second difference|           (spike)
  f1 count of |second difference| > 3 (spike count)
  f2 max|z|                            (spike / extreme)
  f3 mean z[48:64] - mean z[0:16]      (level shift, short)
  f4 lag-1 autocorrelation of z        (frequency)
  f5 std of first differences          (frequency change)
  f6 max|first difference|             (spike / sharp onset)
  f7 mean z[40:64] - mean z[0:24]      (level shift, long)
Features are standardized by train statistics; logistic regression (C classes) trained with Adam.
weights.bin: int32 magic 0x414E4F46, d, D, C; float32 fmu[D], fsd[D], W[D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 300
MAGIC = 0x414E4F46  # "ANOF"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    Xf = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mu = Xf.mean(axis=1, keepdims=True)
    sd = Xf.std(axis=1, keepdims=True)
    sd[sd == 0.0] = 1.0
    Z = (Xf - mu) / sd
    d1 = np.diff(Z, axis=1)                                   # n x 63
    d2 = Z[:, 2:] - 2.0 * Z[:, 1:-1] + Z[:, :-2]              # n x 62
    F = np.stack([
        np.abs(d2).max(axis=1),
        (np.abs(d2) > 3.0).sum(axis=1).astype(np.float64),
        np.abs(Z).max(axis=1),
        Z[:, 48:64].mean(axis=1) - Z[:, 0:16].mean(axis=1),
        (Z[:, :-1] * Z[:, 1:]).mean(axis=1),
        d1.std(axis=1),
        np.abs(d1).max(axis=1),
        Z[:, 40:64].mean(axis=1) - Z[:, 0:24].mean(axis=1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    F = features(X)
    D = F.shape[1]
    fmu, fsd = F.mean(axis=0), F.std(axis=0)
    fsd[fsd == 0.0] = 1.0
    Zf = ((F - fmu) / fsd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = np.zeros((D, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zf[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, d, D, C)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads the weights header (magic ANOF, d, D, C), per-record computes the 8 anomaly
 * statistics exactly as train.py does, standardizes, applies the linear head, and
 * writes one byte (argmax class, first max wins) per input record. */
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

#define MAXD 4096
#define MAXF 64

static double z[MAXD], d1[MAXD - 1 >= 0 ? MAXD - 1 : 1], d2[MAXD - 2 >= 0 ? MAXD - 2 : 1];
static double F[MAXF];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, D, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&D, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x414E4F46 || C < 1 || C > 256 || d < 3 || D < 1 || D > MAXF ||
        nw != 16 + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(wb + 16);
    const float *fsd = fmu + D;
    const float *W = fsd + D;
    const float *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mu = 0.0;
        for (int j = 0; j < d; j++) { z[j] = xi[j] / 255.0 * 8.0 - 4.0; mu += z[j]; }
        mu /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) { z[j] -= mu; var += z[j] * z[j]; }
        var /= d;
        double sd = var > 0.0 ? sqrt(var) : 1.0;
        if (sd <= 0.0) sd = 1.0;
        for (int j = 0; j < d; j++) z[j] /= sd;
        for (int j = 0; j + 1 < d; j++) d1[j] = z[j + 1] - z[j];
        for (int j = 0; j + 2 < d; j++) d2[j] = z[j + 2] - 2.0 * z[j + 1] + z[j];
        int n1 = d - 1, n2 = d - 2;
        double f0 = fabs(d2[0]), c1 = 0.0, f2 = fabs(z[0]);
        for (int j = 0; j < n2; j++) { double a = fabs(d2[j]); if (a > f0) f0 = a; if (a > 3.0) c1 += 1.0; }
        for (int j = 1; j < d; j++) { double a = fabs(z[j]); if (a > f2) f2 = a; }
        double s3a = 0.0, s3b = 0.0;
        for (int j = 48; j < 64 && j < d; j++) s3a += z[j];
        for (int j = 0; j < 16; j++) s3b += z[j];
        double f3 = s3a / 16.0 - s3b / 16.0;
        double ac = 0.0;
        for (int j = 0; j + 1 < d; j++) ac += z[j] * z[j + 1];
        ac /= d;
        double m1 = 0.0, v1 = 0.0;
        for (int j = 0; j < n1; j++) m1 += d1[j];
        m1 /= n1;
        for (int j = 0; j < n1; j++) v1 += (d1[j] - m1) * (d1[j] - m1);
        v1 /= n1;
        double f5 = sqrt(v1);
        double f6 = fabs(d1[0]);
        for (int j = 0; j < n1; j++) { double a = fabs(d1[j]); if (a > f6) f6 = a; }
        double s7a = 0.0, s7b = 0.0;
        for (int j = 40; j < 64 && j < d; j++) s7a += z[j];
        for (int j = 0; j < 24; j++) s7b += z[j];
        double f7 = s7a / 24.0 - s7b / 24.0;
        double raw[MAXF];
        raw[0] = f0; raw[1] = c1; raw[2] = f2; raw[3] = f3;
        raw[4] = ac; raw[5] = f5; raw[6] = f6; raw[7] = f7;
        double sc[256];
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < D; j++) {
            double zf = (raw[j] - (double)fmu[j]) / ((double)fsd[j] != 0.0 ? (double)fsd[j] : 1.0);
            for (int c = 0; c < C; c++) sc[c] += zf * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```