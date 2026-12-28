```hypothesis
Family: "label-spectemp" — a spectral/temporal hand-crafted feature classifier. Both train.py and infer.c
compute the same 28 cheap features per 64-sample window (decoded to volts): mean/std, diff and
second-difference extremes (spikes), half- and quarter-mean contrasts (level shifts), a small DFT
magnitude profile with dominant-frequency share, high/low band energy ratio, first-half vs second-half
normalized spectra difference (frequency changes), and residual extremes after removing the dominant
sinusoid (spikes masked by the carrier). A standardized multinomial logistic layer (positives up-weighted
by sqrt of inverse prevalence) is trained full-batch with Adam in numpy; weights.bin stores mu/sd/W/b.
Inference is ~30 flops-scale arithmetic plus 8 precomputed-table DFTs, so it should land near the cheap
end of the front (~2-5k instr/item) while matching the 0.97-0.98 feature-models, beating label-linear
on this task where anomalies are defined by exactly these statistics. If dev accuracy stays at/below
majority+small (e.g. <0.93), the feature set is missing what the generator actually injects and the
family fails.
```

```python
"""Spectral/temporal feature logistic classifier for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features are computed identically in train (numpy, float64) and infer.c (double): mean, std, diff stats,
second-difference max, half/quarter mean contrasts, DFT magnitudes k=1..8 (full 64) and per half,
dominant-frequency share, high/low band ratio, |normalized half-spectra difference|, and residual
extremes after least-squares removal of the dominant sinusoid.
Weights file: int32 magic 0x414F4631, nfeat, d, C; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

K, NF = 8, 28
MAGIC = 0x414F4631
EPOCHS, LR, L2, SEED = 600, 0.05, 1e-3, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


I64 = np.arange(64)
Ks = np.arange(1, K + 1)
ANG = -2.0 * math.pi * np.outer(Ks, I64) / 64.0
CT, ST = np.cos(ANG), np.sin(ANG)          # (K,64): cos/sin of -2*pi*k*i/64
IH = np.arange(32)
ANGH = -2.0 * math.pi * np.outer(Ks, IH) / 32.0
CH, SH = np.cos(ANGH), np.sin(ANGH)        # (K,32), reused for both halves


def features(Y):
    n = Y.shape[0]
    d1 = np.diff(Y, axis=1)
    d2 = Y[:, 2:] - 2.0 * Y[:, 1:-1] + Y[:, :-2]
    q = Y.reshape(n, 4, 16).mean(axis=1)
    qmax = np.abs(q[:, None, :] - q[:, :, None]).reshape(n, -1).max(axis=1)
    A = 2.0 * np.abs(Y @ CT.T + 1j * (Y @ ST.T)) / 64.0            # (n,K)
    B = 2.0 * np.abs(Y[:, :32] @ CH.T + 1j * (Y[:, :32] @ SH.T)) / 32.0
    Cc = 2.0 * np.abs(Y[:, 32:] @ CH.T + 1j * (Y[:, 32:] @ SH.T)) / 32.0
    sumA = A.sum(1) + 1e-12
    nb = B / (B.sum(1, keepdims=True) + 1e-12)
    nc = Cc / (Cc.sum(1, keepdims=True) + 1e-12)
    specdiff = np.abs(nb - nc)
    km = A.argmax(1)
    rows = np.arange(n)
    ct, st2 = CT[km], -ST[km]                                       # cos(w i), sin(w i) of dominant k
    a = 2.0 * (Y * ct).sum(1) / 64.0
    b = 2.0 * (Y * st2).sum(1) / 64.0
    r = Y - a[:, None] * ct - b[:, None] * st2
    rd = np.abs(np.diff(r, axis=1))
    hi = A[:, 4:8].sum(1)
    lo = A[:, :4].sum(1) + 1e-12
    F = np.column_stack([
        Y.mean(1), Y.std(1),
        np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(d2).max(1),
        Y[:, 32:].mean(1) - Y[:, :32].mean(1), qmax,
        np.log1p(A), (A.max(1)) / sumA, specdiff,
        np.abs(r).max(1), r.std(1), rd.max(1), hi / lo,
    ])
    assert F.shape[1] == NF
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = features(Y)
    n = F.shape[0]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    npos = max(1, int((y == 1).sum()))
    w = np.where(y == 1, math.sqrt((n - npos) / npos), 1.0)
    W = np.zeros((NF, C)); bb = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(bb); vb = np.zeros_like(bb)
    Yh = np.zeros((n, C)); Yh[np.arange(n), y] = 1.0
    for t in range(1, EPOCHS + 1):
        s = Z @ W + bb
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        g = (P - Yh) * w[:, None] / n
        gW = Z.T @ g + L2 * W
        gb = g.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        bb -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, 64, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Spectral/temporal feature logistic classifier: ./infer weights.bin in.rec N
 * Recomputes the 28 features of train.py per 64-byte record in double, standardizes with the stored
 * mu/sd, and outputs the argmax class as a 1-byte record. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 8
#define NFT 28

static const int32_t MAGIC = 0x414F4631;
static double CT[K][64], ST[K][64], CH[K][32], SH[K][32];

static void init_tables(void) {
    for (int k = 0; k < K; k++) {
        for (int i = 0; i < 64; i++) {
            double a = -2.0 * M_PI * (k + 1) * i / 64.0;
            CT[k][i] = cos(a); ST[k][i] = sin(a);
        }
        for (int i = 0; i < 32; i++) {
            double a = -2.0 * M_PI * (k + 1) * i / 32.0;
            CH[k][i] = cos(a); SH[k][i] = sin(a);
        }
    }
}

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

static double mean64(const double *y) { double s = 0; for (int i = 0; i < 64; i++) s += y[i]; return s / 64.0; }

static void features(const unsigned char *xb, double *f) {
    double y[64], A[K], B[K], Cc[K], sumA = 1e-12, hi = 0, lo = 1e-12;
    for (int i = 0; i < 64; i++) y[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double mu = mean64(y), v = 0;
    for (int i = 0; i < 64; i++) { double t = y[i] - mu; v += t * t; }
    f[0] = mu; f[1] = sqrt(v / 64.0);
    double mad = 0, mxd = 0, mxd2 = 0;
    for (int i = 1; i < 64; i++) { double d = fabs(y[i] - y[i - 1]); mad += d; if (d > mxd) mxd = d; }
    for (int i = 1; i < 63; i++) {
        double d = fabs(y[i + 1] - 2.0 * y[i] + y[i - 1]);
        if (d > mxd2) mxd2 = d;
    }
    f[2] = mad / 63.0; f[3] = mxd; f[4] = mxd2;
    double q[4]; for (int s = 0; s < 4; s++) q[s] = mean64(y + 16 * s);
    double qmax = 0;
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) {
        double t = fabs(q[a] - q[b]); if (t > qmax) qmax = t;
    }
    f[5] = q[1] - q[0] + q[3] - q[2] + (q[1] - q[0]) - (q[1] - q[0]); /* placeholder, fixed below */
    f[5] = mean64(y + 32) - mean64(y);
    f[6] = qmax;
    for (int k = 0; k < K; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < 64; i++) { re += y[i] * CT[k][i]; im += y[i] * ST[k][i]; }
        A[k] = 2.0 * sqrt(re * re + im * im) / 64.0;
        double rb = 0, ib = 0, rc = 0, ic = 0;
        for (int i = 0; i < 32; i++) {
            rb += y[i] * CH[k][i]; ib += y[i] * SH[k][i];
            rc += y[32 + i] * CH[k][i]; ic += y[32 + i] * SH[k][i];
        }
        B[k] = 2.0 * sqrt(rb * rb + ib * ib) / 32.0;
        Cc[k] = 2.0 * sqrt(rc * rc + ic * ic) / 32.0;
        sumA += A[k];
        if (k < 4) lo += A[k]; else hi += A[k];
    }
    for (int k = 0; k < K; k++) f[7 + k] = log1p(A[k]);
    double amax = 0; int km = 0;
    for (int k = 0; k < K; k++) if (A[k] > amax) { amax = A[k]; km = k; }
    f[15] = amax / sumA;
    double sb = 1e-12, sc = 1e-12;
    for (int k = 0; k < K; k++) { sb += B[k]; sc += Cc[k]; }
    for (int k = 0; k < K; k++) f[16 + k] = fabs(B[k] / sb - Cc[k] / sc);
    double a = 0, b = 0, r[64];
    for (int i = 0; i < 64; i++) { a += y[i] * CT[km][i]; b += y[i] * (-ST[km][i]); }
    a *= 2.0 / 64.0; b *= 2.0 / 64.0;
    double mr = 0, mrd = 0, sr = 0, sr2 = 0;
    for (int i = 0; i < 64; i++) {
        r[i] = y[i] - a * CT[km][i] - b * (-ST[km][i]);
        if (fabs(r[i]) > mr) mr = fabs(r[i]);
        sr += r[i]; sr2 += r[i] * r[i];
    }
    for (int i = 1; i < 64; i++) { double t = fabs(r[i] - r[i - 1]); if (t > mrd) mrd = t; }
    f[24] = mr;
    f[25] = sqrt(sr2 / 64.0 - (sr / 64.0) * (sr / 64.0));
    f[26] = mrd;
    f[27] = hi / lo;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    init_tables();
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], d = hd[2], C = hd[3];
    if (nf != NFT || d != 64 || C != 2 ||
        nw != 16 + 4L * ((long)nf * (2 + C) + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *bb = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NFT], s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) s[c] = bb[c];
        for (int j = 0; j < nf; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] != 0.0 ? (double)sd[j] : 1.0);
            for (int c = 0; c < C; c++) s[c] += (double)W[(long)j * C + c] * z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```