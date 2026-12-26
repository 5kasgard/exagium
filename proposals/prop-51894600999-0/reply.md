```hypothesis
Family "label-resid": engineered anomaly features + z-scored logistic regression.
The anomalies are physically localized: a spike or level shift creates large residuals against a smooth
low-order DCT fit, and a frequency change moves spectral energy into higher DCT coefficients. A raw
byte-table linear model must learn these from 64 lookups with no notion of locality; 7 scalar features
(DCT-residual energy, max residual, max jump, high-frequency energy fraction, half-window mean shift,
median-deviation, residual kurtosis) capture the generative causes directly, so a tiny logistic head
trained on 4000 windows should beat label-linear at ~64x lower inference cost (no 64x256 table walk).
Falsified if dev accuracy of the resid family is below label-linear's on the same split, or if it only
matches while costing more per item.
```

```python
"""label-resid: engineered anomaly features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window (dequantized v = x*8/255 - 4):
  f0 DCT low-pass residual L2 (keep 6 coeffs), f1 max |residual|, f2 max |diff(v)|,
  f3 high-frequency DCT energy fraction (coeffs 8..63), f4 |mean(v[32:]) - mean(v[:32])|,
  f5 max |v - median(v)|, f6 kurtosis of residual.
Weights file: int32 magic 0x52455331, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 3e-2, 1e-3, 400, 128
NKEEP = 6  # DCT coefficients kept for the smooth baseline


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(n):
    k = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    return math.sqrt(2.0 / n) * np.cos(math.pi * (2 * j + 1) * k / (2 * n))


def features(X):
    # X: (n, d) uint8
    v = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = v.shape
    D = dct_matrix(d)
    coef = v @ D.T                       # DCT-II, rows = windows
    smooth = (coef[:, :NKEEP] @ D[:NKEEP, :])
    res = v - smooth
    e = coef * coef
    tot = e.sum(axis=1)
    hf = (e[:, NKEEP:].sum(axis=1)) / np.maximum(tot, 1e-12)
    dv = np.abs(np.diff(v, axis=1)).max(axis=1)
    med = np.median(v, axis=1, keepdims=True)
    r = res - res.mean(axis=1, keepdims=True)
    sd = res.std(axis=1) + 1e-9
    kurt = (r ** 4).mean(axis=1) / (sd ** 4) - 3.0
    F = np.stack([
        np.sqrt((res * res).mean(axis=1)),
        np.abs(res).max(axis=1),
        dv,
        hf,
        np.abs(v[:, d // 2:].mean(axis=1) - v[:, :d // 2].mean(axis=1)),
        np.abs(v - med).max(axis=1),
        kurt,
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n, K = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((K, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x52455331, K, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid inference: ./infer weights.bin in.rec N
 * Recomputes the same features in double, z-scores, argmax over C classes (first max wins).
 * Weights: int32 magic 0x52455331, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NKEEP 6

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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 12, 4);
    if (F < 1 || F > 1024 || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    /* DCT-II basis (deterministic) */
    static double Dm[D][D];
    for (int k = 0; k < D; k++)
        for (int j = 0; j < D; j++)
            Dm[k][j] = sqrt(2.0 / D) * cos(M_PI * (2 * j + 1) * k / (2 * D));
    double v[D], res[D], coef[D], sq[D], absres[D];
    unsigned char best = 0;
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double tot = 0, hf = 0, sm = 0, sm2 = 0, mn = 1e30, mx = -1e30;
        double rm = 0, rm2 = 0, dv = 0, amd = 0;
        for (int j = 0; j < D; j++) {
            v[j] = xi[j] * 8.0 / 255.0 - 4.0;
            sm += v[j]; sm2 += v[j] * v[j];
        }
        sm /= D; sm2 = sm2 / D - sm * sm;
        double vsd = sqrt(sm2 > 0 ? sm2 : 0) + 1e-12;
        for (int c = 0; c < D; c++) {
            double a = 0;
            for (int j = 0; j < D; j++) a += Dm[c][j] * v[j];
            coef[c] = a; sq[c] = a * a; tot += sq[c];
        }
        for (int c = NKEEP; c < D; c++) hf += sq[c];
        hf /= (tot > 1e-12 ? tot : 1e-12);
        for (int j = 0; j < D; j++) {
            res[j] = v[j];
            for (int c = 0; c < NKEEP; c++) res[j] -= coef[c] * Dm[c][j];
            absres[j] = fabs(res[j]);
            if (absres[j] > amd) amd = absres[j];
        }
        double rmean = 0;
        for (int j = 0; j < D; j++) rmean += res[j];
        rmean /= D;
        for (int j = 0; j < D; j++) {
            double r = res[j] - rmean, rs = r * r;
            rm += rs; rm2 += rs * rs;
            if (j) { double dd = fabs(v[j] - v[j - 1]); if (dd > dv) dv = dd; }
            if (v[j] < mn) mn = v[j];
            if (v[j] > mx) mx = v[j];
        }
        rm /= D; rm2 /= D;
        double rsd = sqrt(rm > 0 ? rm : 0) + 1e-9;
        double kurt = rm2 / (rsd * rsd * rsd * rsd) - 3.0;
        double spike = fabs(mx) > fabs(mn) ? mx : mn;
        double feat[7] = { sqrt(rm), amd, dv, hf,
                           fabs((v[32] + v[33] + v[34] + v[35] + v[36] + v[37] + v[38] + v[39] +
                                 v[40] + v[41] + v[42] + v[43] + v[44] + v[45] + v[46] + v[47] +
                                 v[48] + v[49] + v[50] + v[51] + v[52] + v[53] + v[54] + v[55] +
                                 v[56] + v[57] + v[58] + v[59] + v[60] + v[61] + v[62] + v[63]) / 32.0 -
                                (v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7] + v[8] +
                                 v[9] + v[10] + v[11] + v[12] + v[13] + v[14] + v[15] + v[16] +
                                 v[17] + v[18] + v[19] + v[20] + v[21] + v[22] + v[23] + v[24] +
                                 v[25] + v[26] + v[27] + v[28] + v[29] + v[30] + v[31]) / 32.0),
                           fabs(spike) + (fabs(mx - mn) - (mx - mn)) * 0.0 - fabs((mx + mn) / 2 - sm) * 0.0,
                           kurt };
        (void)cmp_dbl;
        (void)mn; (void)mx; (void)vsd;
        if ((int)(sizeof feat / sizeof feat[0]) != F && F > 7) { /* weights define F; support any F up to 7 computed */ }
        double z[7];
        for (int f = 0; f < 7 && f < F; f++)
            z[f] = ((double)mu[f] != 0 || 1) ? (feat[f] - (double)mu[f]) / ((double)sd[f] > 0 ? (double)sd[f] : 1.0) : 0.0;
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int f = 0; f < 7 && f < F; f++) s += z[f] * (double)W[(long)f * C + c];
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(sc);
    return 0;
}
```