```hypothesis
Family: label-fourfeat — a fixed, interpretable feature extractor for 64-sample windows (mean, std,
first-half vs second-half mean shift, max consecutive jump, max z-score spike, count of >3-sigma
points, per-block and total sign-change counts, and log DFT band energies k=1..12) followed by a
multinomial logistic regression trained full-batch in numpy.
Why it should do well: all three injected anomaly types (spike, +6sd level shift, frequency change)
map directly onto individual features (maxz/cnt3, halfdiff, DFT band ratio / sign changes), while
plain byte-table linear models must learn these statistics from raw byte lookups with only 4000
samples (10% positives). The feature model should beat label-linear accuracy and its inference cost
(~20 flops-feature dot product, no 64x256 table walk) should be far lower per item.
Failure mode: if dev accuracy <= label-linear's, the hand features miss the generator's anomaly
signature (e.g. anomalies not visible in these statistics) and the family should be dropped.
Both training (deterministic zeros init, full-batch GD, no RNG) and inference (pure C doubles)
are byte-reproducible.
```

```python
"""label-fourfeat: hand-crafted window statistics + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (per record of d bytes, byte b -> v = b*8/255 - 4):
  mean, std, mean(v[d/2:])-mean(v[:d/2]), max|diff|, max|z|, count(|z|>3),
  sign changes per block (d//4 blocks), total sign changes,
  log1p(DFT power k=1..12 / d), log1p(var).
Standardized, then softmax regression, full-batch GD (deterministic, no RNG).
Weights: int32 magic 0x31525446, d, m, C, 0; float32 mu[m], sd[m], W[m*C], b[C]."""
import json, math, struct, sys

import numpy as np

ITERS, LR0, L2 = 3000, 0.5, 1e-3
NFREQ = 12
MAGIC = 0x31525446  # "FTR1"


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mean = v.mean(axis=1)
    var = v.var(axis=1)
    sd = np.sqrt(var)
    sds = np.where(sd > 1e-12, sd, 1.0)
    z = (v - mean[:, None]) / sds[:, None]
    cols = [mean, sd]
    h = d // 2
    cols.append(v[:, h:].mean(axis=1) - v[:, :h].mean(axis=1))
    cols.append(np.abs(np.diff(v, axis=1)).max(axis=1) if d > 1 else np.zeros(n))
    cols.append(np.abs(z).max(axis=1))
    cols.append((np.abs(z) > 3.0).sum(axis=1).astype(np.float64))
    nb = d // 4
    if nb > 0:
        vb = v[:, :nb * 4].reshape(n, nb, d // nb if False else 4) if False else v[:, :nb * 4].reshape(n, nb, 4) if d == nb * 4 else None
    # sign changes per block of size d//nb
    if nb > 0:
        bs = d // nb
        vb = v[:, :nb * bs].reshape(n, nb, bs)
        sgn = np.sign(vb)
        sc = (sgn[:, :, 1:] * sgn[:, :, :-1] < 0).sum(axis=2)
        for j in range(nb):
            cols.append(sc[:, j].astype(np.float64))
        cols.append(sc.sum(axis=1).astype(np.float64))
    else:
        nb = 0
    t = np.arange(d)
    for k in range(1, NFREQ + 1):
        ang = 2.0 * math.pi * k * t / d
        cs = v @ np.cos(ang)
        sn = v @ np.sin(ang)
        cols.append(np.log1p((cs * cs + sn * sn) / d))
    cols.append(np.log1p(var))
    return np.stack(cols, axis=1), nb


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F, nb = features(X)
    m = F.shape[1]
    mu = F.mean(axis=0)
    sdv = F.std(axis=0)
    sdv = np.where(sdv > 1e-12, sdv, 1.0)
    Z = (F - mu) / sdv
    n = Z.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((m, C))
    b = np.zeros(C)
    for it in range(ITERS):
        lr = LR0 / (1.0 + it / 500.0)
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        W -= lr * gW
        b -= lr * gb
    out = struct.pack("<5i", MAGIC, d, m, C, nb)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fourfeat: ./infer weights.bin in.rec N
 * Weight format (from train.py): int32 magic 0x31525446, d, m, C, nb;
 * float32 mu[m], sd[m], W[m*C], b[C]. Output: one byte per record, argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFREQ 12
#define MAGIC 0x31525446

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], m = hd[2], C = hd[3], nb = hd[4];
    if (d < 2 || m < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * (2L * m + (long)m * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *sdv = mu + m;
    const float *W = sdv + m, *b = W + (long)m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * m);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double mean = 0.0, var = 0.0;
        for (int j = 0; j < d; j++) mean += v[j];
        mean /= d;
        for (int j = 0; j < d; j++) { double e = v[j] - mean; var += e * e; }
        var /= d;
        double sd = sqrt(var); if (sd < 1e-12) sd = 1e-12;
        int p = 0;
        f[p++] = mean; f[p++] = sd;
        int h = d / 2, m2 = 0;
        for (int j = h; j < d; j++) m2 += v[j];
        for (int j = 0; j < h; j++) m2 -= v[j];
        f[p++] = m2 / d;
        double mx = 0.0, mxz = 0.0; int c3 = 0;
        for (int j = 1; j < d; j++) { double a = fabs(v[j] - v[j-1]); if (a > mx) mx = a; }
        for (int j = 0; j < d; j++) {
            double z = fabs(v[j] - mean) / sd;
            if (z > mxz) mxz = z;
            if (z > 3.0) c3++;
        }
        f[p++] = mx; f[p++] = mxz; f[p++] = (double)c3;
        if (nb > 0) {
            int bs = d / nb;
            double tot = 0.0;
            for (int bl = 0; bl < nb; bl++) {
                int c = 0;
                for (int j = 1; j < bs; j++) {
                    double a = v[bl * bs + j - 1], e = v[bl * bs + j];
                    if ((a > 0 && e < 0) || (a < 0 && e > 0)) c++;
                }
                f[p++] = (double)c; tot += c;
            }
            f[p++] = tot;
        }
        for (int kk = 1; kk <= NFREQ; kk++) {
            double cs = 0.0, sn = 0.0;
            for (int t = 0; t < d; t++) {
                double ang = 2.0 * M_PI * kk * t / d;
                cs += v[t] * cos(ang); sn += v[t] * sin(ang);
            }
            f[p++] = log1p((cs * cs + sn * sn) / d);
        }
        f[p++] = log1p(var);
        if (p != m) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < m; j++)
                s += (f[j] - (double)mu[j]) / (double)sdv[j] * (double)W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout); fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```