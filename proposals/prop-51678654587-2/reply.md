```hypothesis
Family: "spectral-logistic" — handcrafted spectral/residual features plus a trained logistic layer, a new family (not table/GBDT/kNN/n-gram/WiSARD).
Why here: the anomalies are structured — a +−8sd spike, a +6sd level shift, or a frequency change on a 64-sample noisy sinusoid. After removing the per-window linear trend and normalizing, each anomaly type leaves a distinct scalar signature: spike → max |residual z| and max first difference; level shift → half-mean gap; frequency change → dominant-bin mismatch between independent fits of the two halves, high-frequency energy fraction, and larger residual after refitting the best whole-window sinusoid. An 11-feature logistic model should separate these far better than a linear model on raw byte tables, at ~100 flops per item (much cheaper than label-linear's 64×W table dot product).
We store standardized-invariant weights (mu/sd baked in), trained by deterministic full-batch gradient descent — no RNG, so byte-identical weights on retraining.
Falsification: if dev accuracy is at or below label-linear (i.e., not meaningfully above the 0.895 majority floor / linear's score), the residual features do not capture the injected anomalies and the family should be dropped.
```

```python
"""Spectral-residual feature family for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Per window (64 bytes -> floats (b*8/255)-4): z-score, remove linear trend, then 11 features:
max|z|, mean|z|, half-mean gap, best whole-window sinusoid amplitude (freq grid k/128, k=2..32),
residual std after removing that sinusoid, best half-fit bin (each half, grid k/32, k=1..8),
half power ratio, residual std after per-half refit, high-frequency energy fraction (bins>=10 of 1..31),
max |first difference|. Logistic regression on standardized features, full-batch GD 8000 iters lr 0.3 L2 1e-4.
Weights: int32 magic 0x414E4631, NF, C(=2); float32 W[C][NF], b[C] (per-window standardization baked in)."""
import json, struct, sys

import numpy as np

NF = 11
MAGIC = 0x414E4631
FW = np.arange(2, 33) / 128.0
FH = np.arange(1, 9) / 32.0
IDX = np.arange(64)
IDXH = np.arange(32)
MSIN = np.sin(2 * np.pi * np.outer(FW, IDX))
MCOS = np.cos(2 * np.pi * np.outer(FW, IDX))
MSINH = np.sin(2 * np.pi * np.outer(FH, IDXH))
MCOSH = np.cos(2 * np.pi * np.outer(FH, IDXH))
BIN = np.arange(1, 32)
BSIN = np.sin(2 * np.pi * np.outer(BIN / 64.0, IDX))
BCOS = np.cos(2 * np.pi * np.outer(BIN / 64.0, IDX))


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    sd = np.where(sd <= 0, 1.0, sd)
    z = (x - mu) / sd
    im = 31.5
    iv = ((IDX - im) ** 2).sum()
    zm = z.mean(1, keepdims=True)
    b = ((z - zm) * (IDX - im)).sum(1, keepdims=True) / iv
    r = z - (zm + b * (IDX - im))
    rsd = r.std(1, keepdims=True)
    rsd = np.where(rsd <= 0, 1.0, rsd)
    rn = r / rsd
    n = len(x)
    ar = np.arange(n)
    f = np.empty((n, NF))
    f[:, 0] = np.abs(rn).max(1)
    f[:, 1] = np.abs(rn).mean(1)
    f[:, 2] = np.abs(rn[:, :32].mean(1) - rn[:, 32:].mean(1))
    S = rn @ MSIN.T
    C = rn @ MCOS.T
    A = 2.0 * np.hypot(S, C) / 64.0
    best = A.argmax(1)
    f[:, 3] = A[ar, best]
    Sb, Cb = S[ar, best][:, None], C[ar, best][:, None]
    rr = rn - (2.0 / 64.0) * (Sb * MSIN[best] + Cb * MCOS[best])
    f[:, 4] = rr.std(1)
    S1 = rn[:, :32] @ MSINH.T
    C1 = rn[:, :32] @ MCOSH.T
    S2 = rn[:, 32:] @ MSINH.T
    C2 = rn[:, 32:] @ MCOSH.T
    P1 = 2.0 * (S1 ** 2 + C1 ** 2) / 32.0
    P2 = 2.0 * (S2 ** 2 + C2 ** 2) / 32.0
    b1, b2 = P1.argmax(1), P2.argmax(1)
    f[:, 5] = b1
    f[:, 6] = b2
    f[:, 7] = P1[ar, b1] / (P1[ar, b1] + P2[ar, b2] + 1e-300)
    rr2 = rn.copy()
    rr2[:, :32] -= (2.0 / 32.0) * (S1[ar, b1][:, None] * MSINH[b1] + C1[ar, b1][:, None] * MCOSH[b1])
    rr2[:, 32:] -= (2.0 / 32.0) * (S2[ar, b2][:, None] * MSINH[b2] + C2[ar, b2][:, None] * MCOSH[b2])
    f[:, 8] = rr2.std(1)
    PB = (rn @ BSIN.T) ** 2 + (rn @ BCOS.T) ** 2
    f[:, 9] = PB[:, 9:].sum(1) / (PB.sum(1) + 1e-300)
    f[:, 10] = np.abs(np.diff(rn, axis=1)).max(1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd <= 0, 1.0, sd)
    Z = (F - mu) / sd
    w = np.zeros(NF)
    bb = 0.0
    for _ in range(8000):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + bb)))
        g = (p - y) / len(y)
        w -= 0.3 * (Z.T @ g + 1e-4 * w)
        bb -= 0.3 * g.sum()
    wb = w / sd
    bb2 = bb - float((w * mu / sd).sum())
    W = np.stack([-wb, wb]).astype("<f4")
    B = np.array([-bb2, bb2], dtype="<f4")
    open(sys.argv[4], "wb").write(struct.pack("<3i", MAGIC, NF, 2) + W.tobytes() + B.tobytes())


if __name__ == "__main__":
    main()
```

```c
/* Spectral-residual feature model for the anomaly task: ./infer weights.bin in.rec N
 * Each record is 64 bytes; output is one byte, the argmax class (first max wins).
 * Weights format (see train.py): int32 magic 0x414E4631, int32 NF(=11), int32 C(=2),
 * then C*NF float32 W[C][NF], then C float32 b[C]. Features are computed in double,
 * identical grids/formulas to train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11
#define D 64
#define MAGIC 0x414E4631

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

static double mean_of(const double *v, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n;
}

static double std_of(const double *v, int n, double m) {
    double s = 0; for (int i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
    return sqrt(s / n);
}

static void feats(const unsigned char *xb, double *f) {
    double x[D], z[D], r[D], rr[D];
    double mu = 0, sd = 0;
    for (int i = 0; i < D; i++) { x[i] = xb[i] * 8.0 / 255.0 - 4.0; mu += x[i]; }
    mu /= D;
    for (int i = 0; i < D; i++) sd += (x[i] - mu) * (x[i] - mu);
    sd = sqrt(sd / D); if (sd <= 0) sd = 1;
    for (int i = 0; i < D; i++) z[i] = (x[i] - mu) / sd;
    const double im = (D - 1) / 2.0;
    double iv = 0, zm = 0, num = 0;
    for (int i = 0; i < D; i++) { iv += (i - im) * (i - im); zm += z[i]; }
    zm /= D;
    for (int i = 0; i < D; i++) num += (z[i] - zm) * (i - im);
    double b = num / iv;
    for (int i = 0; i < D; i++) r[i] = z[i] - (zm + b * (i - im));
    double rsd = std_of(r, D, mean_of(r, D)); if (rsd <= 0) rsd = 1;
    for (int i = 0; i < D; i++) r[i] /= rsd;
    double mx = 0, ma = 0;
    for (int i = 0; i < D; i++) { double a = fabs(r[i]); if (a > mx) mx = a; ma += a; }
    f[0] = mx; f[1] = ma / D;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += r[i]; m2 += r[32 + i]; }
    f[2] = fabs(m2 - m1) / 32.0;
    double bestA = -1, bS = 0, bC = 0, bF = 0;
    for (int k = 2; k <= 32; k++) {
        double w = 2.0 * M_PI * k / 128.0, S = 0, C = 0;
        for (int i = 0; i < D; i++) { S += r[i] * sin(w * i); C += r[i] * cos(w * i); }
        double A = 2.0 * sqrt(S * S + C * C) / D;
        if (A > bestA) { bestA = A; bS = S; bC = C; bF = w; }
    }
    f[3] = bestA;
    for (int i = 0; i < D; i++) rr[i] = r[i] - (2.0 / D) * (bS * sin(bF * i) + bC * cos(bF * i));
    f[4] = std_of(rr, D, mean_of(rr, D));
    double S1[8], C1[8], S2[8], C2[8], P1[8], P2[8], WH[8];
    for (int k = 0; k < 8; k++) {
        double w = 2.0 * M_PI * (k + 1) / 32.0; WH[k] = w;
        double s1 = 0, c1 = 0, s2 = 0, c2 = 0;
        for (int i = 0; i < 32; i++) {
            double si = sin(w * i), ci = cos(w * i);
            s1 += r[i] * si; c1 += r[i] * ci; s2 += r[32 + i] * si; c2 += r[32 + i] * ci;
        }
        S1[k] = s1; C1[k] = c1; S2[k] = s2; C2[k] = c2;
        P1[k] = 2.0 * (s1 * s1 + c1 * c1) / 32.0;
        P2[k] = 2.0 * (s2 * s2 + c2 * c2) / 32.0;
    }
    int b1 = 0, b2 = 0; double p1 = P1[0], p2 = P2[0];
    for (int k = 1; k < 8; k++) {
        if (P1[k] > p1) { p1 = P1[k]; b1 = k; }
        if (P2[k] > p2) { p2 = P2[k]; b2 = k; }
    }
    f[5] = (double)b1; f[6] = (double)b2;
    f[7] = p1 / (p1 + p2 + 1e-300);
    for (int i = 0; i < 32; i++) {
        rr[i] = r[i] - (2.0 / 32.0) * (S1[b1] * sin(WH[b1] * i) + C1[b1] * cos(WH[b1] * i));
        rr[32 + i] = r[32 + i] - (2.0 / 32.0) * (S2[b2] * sin(WH[b2] * i) + C2[b2] * cos(WH[b2] * i));
    }
    f[8] = std_of(rr, D, mean_of(rr, D));
    double tot = 0, hi = 0;
    for (int k = 1; k < 32; k++) {
        double w = 2.0 * M_PI * k / 64.0, S = 0, C = 0;
        for (int i = 0; i < D; i++) { S += r[i] * sin(w * i); C += r[i] * cos(w * i); }
        double P = (S * S + C * C) / 32.0;
        tot += P; if (k >= 10) hi += P;
    }
    f[9] = hi / (tot + 1e-300);
    double md = 0;
    for (int i = 1; i < D; i++) { double d = fabs(r[i] - r[i - 1]); if (d > md) md = d; }
    f[10] = md;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf, C;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf != NF || C != 2 || nw != 12 + 4L * C * NF + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 12), *B = (const float *)(wb + 12 + 4L * C * NF);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, f);
        double sc[2];
        for (int c = 0; c < C; c++) {
            double s = B[c];
            for (int j = 0; j < NF; j++) s += (double)W[(long)c * NF + j] * f[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```