```hypothesis
Family: "label-anofeat" — hand-crafted anomaly features (per-window z-scores, then spike/spectral statistics: max|z|, max|2nd diff|, RMS of 1st/2nd differences, half-window mean shift, max deviation from a 3-tap smooth, lag-1 autocorrelation difference between halves, tail count of large 2nd diffs, range, max|1st diff|) fed to a plain logistic regression (stdlib+numpy, deterministic Adam).
Why it should do well: all three injected anomaly types (spike, level shift, frequency change) produce large, specific values in these statistics, while the sinusoid background is smooth and low-dimensional; a 10-feature linear model trained on 4000 windows should beat a 64*256-table linear model that must learn temporal structure from raw bytes, and inference is ~50 flops/item — far cheaper than any table lookup family.
Falsification: if dev accuracy of this family is <= label-linear's dev accuracy (or the checker rejects it), the engineered features do not separate the anomaly types and the family should be dropped.
```

```python
"""label-anofeat: engineered anomaly features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, numpy only)
Features are computed per window on z-scored samples: spike/shift/frequency statistics.
Weights: int32 magic 0x414E4F31, D, F, C; float32 fmean[F], finv_sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

EPS = 1e-6
MAGIC = 0x414E4F31
SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def corr1(v):
    u, w = v[:, :-1], v[:, 1:]
    uc = u - u.mean(1, keepdims=True)
    wc = w - w.mean(1, keepdims=True)
    den = np.sqrt((uc * uc).sum(1) * (wc * wc).sum(1))
    return (uc * wc).sum(1) / np.maximum(den, EPS)


def feats(X):
    Xf = X.astype(np.float64)
    m = Xf.mean(1, keepdims=True)
    s = np.maximum(Xf.std(1, keepdims=True), EPS)
    z = (Xf - m) / s
    d1 = z[:, 1:] - z[:, :-1]
    d2 = z[:, 2:] - 2.0 * z[:, 1:-1] + z[:, :-2]
    sm = (z[:, :-2] + z[:, 1:-1] + z[:, 2:]) / 3.0
    f = [
        np.abs(z).max(1),                                  # spike
        np.abs(d2).max(1),                                 # spike / shift edge / freq
        np.sqrt((d1 * d1).mean(1)),                        # roughness
        np.abs(z[:, 32:].mean(1) - z[:, :32].mean(1)),     # level shift
        np.sqrt((d2 * d2).mean(1)),                        # hf energy (freq change)
        np.abs(z[:, 1:-1] - sm).max(1),                    # point outlier vs smooth
        np.abs(corr1(d1[:, :31]) - corr1(d1[:, 32:])),     # freq change across halves
        (np.abs(d2) > 1.5).mean(1),                        # hf tail fraction
        z.max(1) - z.min(1),                               # range
        np.abs(d1).max(1),                                 # biggest jump
    ]
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    D = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = F.shape[0]
    fmu = F.mean(0)
    fsd = np.maximum(F.std(0), EPS)
    Z = (F - fmu) / fsd

    rng = np.random.default_rng(SEED)
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, D, F.shape[1], C)
    out += fmu.astype("<f4").tobytes()
    out += (1.0 / fsd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the engineered features per 64-byte window (double precision), applies
 * train-time standardization and a linear logistic layer, outputs the argmax class.
 * Weights: int32 magic 0x414E4F31, D, F, C; float32 fmean[F], finv_sd[F], W[F*C], b[C]. */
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

#define MAXF 32
static double Z[64], D1[63], D2[62], FV[MAXF];

static void compute_feats(const unsigned char *x, int d, int F) {
    double m = 0.0;
    for (int i = 0; i < d; i++) m += x[i];
    m /= d;
    double v = 0.0;
    for (int i = 0; i < d; i++) { double t = x[i] - m; v += t * t; }
    v /= d;
    double s = sqrt(v); if (s < 1e-6) s = 1e-6;
    for (int i = 0; i < d; i++) Z[i] = (x[i] - m) / s;
    int nd1 = d - 1, nd2 = d - 2;
    for (int i = 0; i < nd1; i++) D1[i] = Z[i + 1] - Z[i];
    for (int i = 0; i < nd2; i++) D2[i] = Z[i + 2] - 2.0 * Z[i + 1] + Z[i];
    double f0 = 0, f1 = 0, f2 = 0, f5 = 0, f9 = 0, f7 = 0, f4 = 0;
    for (int i = 0; i < d; i++) { double a = fabs(Z[i]); if (a > f0) f0 = a; }
    for (int i = 0; i < nd2; i++) {
        double a = fabs(D2[i]); if (a > f1) f1 = a;
        f4 += D2[i] * D2[i];
        if (a > 1.5) f7 += 1.0;
    }
    f4 = sqrt(f4 / nd2); f7 /= nd2;
    for (int i = 0; i < nd1; i++) { f2 += D1[i] * D1[i]; double a = fabs(D1[i]); if (a > f9) f9 = a; }
    f2 = sqrt(f2 / nd1);
    double mh1 = 0, mh2 = 0;
    for (int i = 0; i < 32; i++) mh1 += Z[i];
    for (int i = 32; i < d; i++) mh2 += Z[i];
    double f3 = fabs(mh2 / (d - 32) - mh1 / 32);
    for (int i = 1; i < d - 1; i++) {
        double a = fabs(Z[i] - (Z[i - 1] + Z[i + 1]) / 3.0 * 1.5 + Z[i] / 6.0); /* (Z[i-1]+Z[i]+Z[i+1])/3 */
        a = fabs(Z[i] - (Z[i - 1] + Z[i] + Z[i + 1]) / 3.0);
        if (a > f5) f5 = a;
    }
    /* lag-1 correlation of first-difference halves */
    double f6 = 0.0;
    {
        int L1 = 31, L2s = nd1 - 32;
        double u1 = 0, w1 = 0, u2 = 0, w2 = 0;
        for (int i = 32; i < nd1; i++) { u2 += D1[i]; w2 += D1[i + 1]; }
        for (int i = 0; i < L1; i++) { u1 += D1[i]; w1 += D1[i + 1]; }
        u1 /= L1; w1 /= L1; u2 /= L2s; w2 /= L2s;
        double c1 = 0, d1n = 0, d2n = 0, c2 = 0;
        for (int i = 0; i < L1; i++) {
            double a = D1[i] - u1, b = D1[i + 1] - w1;
            c1 += a * b; d1n += a * a; d2n += b * b;
        }
        double e1 = sqrt(d1n * d2n); if (e1 < 1e-6) e1 = 1e-6;
        double r1 = c1 / e1;
        d1n = d2n = c2 = 0;
        for (int i = 32; i < nd1; i++) {
            double a = D1[i] - u2, b = D1[i + 1] - w2;
            c2 += a * b; d1n += a * a; d2n += b * b;
        }
        double e2 = sqrt(d1n * d2n); if (e2 < 1e-6) e2 = 1e-6;
        double r2 = c2 / e2;
        f6 = fabs(r1 - r2);
    }
    double zmin = Z[0], zmax = Z[0];
    for (int i = 1; i < d; i++) { if (Z[i] < zmin) zmin = Z[i]; if (Z[i] > zmax) zmax = Z[i]; }
    double all[10] = {f0, f1, f2, f3, f4, f5, f6, f7, zmax - zmin, f9};
    for (int i = 0; i < F && i < 10; i++) FV[i] = all[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], F = hd[2], C = hd[3];
    if (D < 1 || D > 4096 || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(hd + 4);
    const float *finv = fmu + F;
    const float *W = finv + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_feats(xi, D, F);
        double sc[256];
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double zj = (FV[j] - (double)fmu[j]) * (double)finv[j];
            for (int c = 0; c < C; c++) sc[c] += zj * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```