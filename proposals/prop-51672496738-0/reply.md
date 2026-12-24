```hypothesis
Family: label-anostat — a hand-crafted anomaly-statistic feature extractor + logistic head, with the statistics baked into infer.c (no lookup tables).
The three anomaly types are exactly what simple window statistics detect: a ±8sd spike dominates the max smoothed residual and max first difference; a +6sd level shift dominates a half-mean CUSUM statistic; a frequency change shows up as a change in zero-crossing rate between window halves. All statistics normalized by a per-window noise scale (sd of second differences), making them invariant to amplitude/phase. A 4-feature logistic model should separate the classes almost linearly, beating label-linear (which must learn byte-level tables against varying sinusoid phase/frequency) on dev accuracy at ~100x lower instructions per item (O(d) arithmetic, no tables).
Falsification: if dev accuracy of anostat ≤ label-linear (or ≈ majority 0.895), the statistics do not capture the injected anomaly types and the family fails.
```

```python
"""label-anostat: window anomaly statistics + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features per 64-byte window (raw byte values y):
  f1 = max_i |y_i - mean(y_{i-2..i+2})| / sd      (spike)
  f2 = max_t |mean(y[:t]) - mean(y[t:])| / sd     (level shift), t = 8..56
  f3 = max_i |y_{i+1} - y_i| / sd                 (narrow spike / jump)
  f4 = |zero_crossings(first half) - zero_crossings(second half)|  (frequency change)
  sd = sqrt(mean((y_{i+2} - 2 y_{i+1} + y_i)^2) / 6), floored at 1e-6
Logistic regression, full-batch Adam (lr 0.1, 4000 steps, L2 1e-3), float64 throughout.
Weights file: int32 magic 0x54534E41 ("ANST"), int32 nfeat=4, float32 w[4], float32 b."""
import json, struct, sys

import numpy as np

NF, LR, L2, STEPS = 4, 0.1, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: int64 array (n, 64) of byte values. All arithmetic in float64, fixed order.
    n, d = X.shape
    Y = X.astype(np.float64)
    # moving mean, window 5, edge-clamped (same index order as the C code)
    S = np.empty((n, d))
    for i in range(d):
        S[:, i] = sum(Y[:, max(0, i - 2) + j] for j in range(min(2, d - 1 - i) + min(2, i) + 1)) \
            / float(min(2, d - 1 - i) + min(2, i) + 1)
    R = Y - S
    D2 = Y[:, 2:] - 2.0 * Y[:, 1:-1] + Y[:, :-2]
    SD = np.sqrt((D2 * D2).mean(axis=1) / 6.0)
    SD = np.maximum(SD, 1e-6)
    f1 = np.abs(R).max(axis=1) / SD
    csum = np.abs(np.cumsum(Y, axis=1)[:, 8:57] / np.arange(8, 57)[None, :]
                  - (np.cumsum(Y, axis=1)[:, -1, None] - np.cumsum(Y, axis=1)[:, 8:57])
                  / np.arange(64 - 8, 64 - 56, -1.0)[None, :])
    f2 = csum.max(axis=1) / SD
    DY = Y[:, 1:] - Y[:, :-1]
    f3 = np.abs(DY).max(axis=1) / SD
    dy = X[:, 1:] - X[:, :-1]
    zc = (dy[:, :-1] * dy[:, 1:] < 0)
    n1 = zc[:, :30].sum(axis=1)
    n2 = zc[:, 32:].sum(axis=1)
    f4 = np.abs(n1 - n2).astype(np.float64)
    return np.stack([f1, f2, f3, f4], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = F.shape[0]
    w = np.zeros(NF)
    b = 0.0
    m = np.zeros(NF); v = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        z = F @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) / n
        gw = F.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x54534E41, NF) + w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat: ./infer weights.bin in.rec N
 * Recomputes the same window statistics as train.py (double, identical op order) and applies
 * a logistic threshold. Weights: int32 magic 0x54534E41, int32 nfeat, float32 w[nfeat], float32 b. */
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

#define D 64

static void feat(const unsigned char *y, double *F) {
    double S[D], R[D], D2[D - 2], DY[D - 1], sd, sum = 0.0;
    int i, t;
    for (i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > D - 1 ? D - 1 : i + 2;
        double s = 0.0;
        for (int j = lo; j <= hi; j++) s += (double)y[j];
        S[i] = s / (double)(hi - lo + 1);
        R[i] = (double)y[i] - S[i];
        sum += (double)y[i];
    }
    for (i = 0; i < D - 2; i++) D2[i] = (double)y[i + 2] - 2.0 * (double)y[i + 1] + (double)y[i];
    double ms = 0.0;
    for (i = 0; i < D - 2; i++) ms += D2[i] * D2[i];
    sd = ms / (double)(D - 2) / 6.0;
    if (sd < 0.0) sd = 0.0;
    /* sqrt of nonnegative double: IEEE correctly rounded, matches Python */
    sd = 1.0; { double g = ms / (double)(D - 2) / 6.0; if (g > 0.0) { double r = g, q = 0.5 * r; int it; for (it = 0; it < 60; it++) { q = 0.5 * (q + r / q); } sd = q; } }
    if (sd < 1e-6) sd = 1e-6;
    double f1 = 0.0, f3 = 0.0;
    for (i = 0; i < D; i++) { double a = R[i] < 0 ? -R[i] : R[i]; if (a > f1) f1 = a; }
    double f2 = 0.0, c = 0.0;
    for (i = 0; i < D - 1; i++) DY[i] = (double)y[i + 1] - (double)y[i];
    for (i = 0; i < D - 1; i++) { double a = DY[i] < 0 ? -DY[i] : DY[i]; if (a > f3) f3 = a; }
    for (t = 8; t <= 56; t++) {
        double left = 0.0;
        for (i = 0; i < t; i++) left += (double)y[i];
        double lm = left / (double)t;
        double rm = (sum - left) / (double)(D - t);
        double a = lm - rm; if (a < 0) a = -a;
        if (a > f2) f2 = a;
    }
    int n1 = 0, n2 = 0;
    for (i = 0; i < 30; i++) if (DY[i] * DY[i + 1] < 0.0) n1++;
    for (i = 32; i < D - 2 + 1 - 1; i++) if (i + 1 < D - 1 && DY[i] * DY[i + 1] < 0.0) n2++;
    (void)c;
    F[0] = f1 / sd; F[1] = f2 / sd; F[2] = f3 / sd; F[3] = (double)(n1 > n2 ? n1 - n2 : n2 - n1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x53 || wb[3] != 0x54) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != 4 || nw != 8 + (long)nf * 4 + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    float wf[4]; double w[4], b;
    memcpy(wf, wb + 8, 4 * nf);
    for (int i = 0; i < nf; i++) w[i] = (double)wf[i];
    float bf; memcpy(&bf, wb + 8 + 4 * nf, 4); b = (double)bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double F[4]; feat(xi, F);
        double z = b;
        for (int j = 0; j < 4; j++) z += w[j] * F[j];
        unsigned char cls = z > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```