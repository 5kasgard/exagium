```hypothesis
Family: "feat-ridge-logit" — handcrafted time-series anomaly features (top-2 |z|, counts beyond
thresholds, diff/second-diff extremes, first/second-half mean shift, per-quarter-block std ratio,
zero crossings, lag-1 autocorrelation, slope) standardized, then a weighted (class-balanced)
L2 logistic regression fit by deterministic IRLS, with the decision threshold tuned on the card's
tuning split (last 20% of train.in).
Why: the three injected anomaly types (spike, level shift, frequency change) are exactly captured
by point-outlier, mean-shift, and block-variance features; a 64-dim raw z-scored linear model
(label-linear) must learn these from scratch with limited data, while this family hands them the
right statistics, so it should beat label-linear accuracy and classify with ~22 multiply-adds per
item (far cheaper than any learned table over 64x256).
Falsification: if dev accuracy of this family is <= label-linear's on this card (or its per-item
cost is not lower at equal accuracy), the feature set does not capture the anomaly modes better
than raw pixels and the family should be dropped.
```

```python
"""Feature-based logistic family for the anomaly card (feat-ridge-logit).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless, single thread)
Pipeline: bytes -> float signal v = b*8/255 - 4; 22 handcrafted features; standardize (train stats);
class-weighted L2 logistic regression via IRLS (40 Newton steps); decision threshold tuned on the
tuning split (last 20% of train.in in file order); then weights fixed on the full train set.
weights.bin: int32 magic 0x46474431 ('FGD1'), F, C, L; float32 w[F], bias (threshold-folded),
fmu[F], fsd[F]. infer predicts class 1 iff sum w_f * (f_f - fmu_f)/fsd_f + bias > 0."""
import json
import struct
import sys

import numpy as np

MAGIC = 0x46474431
LAM = 1.0
ITERS = 40


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    """V: float64 (n, L) raw signal. Returns (n, 22) features, order fixed (see infer.c)."""
    n, L = V.shape
    mu = V.mean(1, keepdims=True)
    sd = V.std(1, keepdims=True)
    sd = np.maximum(sd, 1e-6)
    Z = (V - mu) / sd
    az = np.abs(Z)
    top = np.sort(az, 1)[:, -2:]              # [2nd largest |z|, largest |z|]
    D = np.diff(V, 1, 1)
    DD = np.diff(V, 2, 1)
    ad = np.abs(D)
    atop = np.sort(ad, 1)[:, -2:]             # [2nd largest |d|, largest |d|]
    half = L // 2
    B = L // 4
    blocks = V.reshape(n, 4, B)
    bm = blocks.mean(2, keepdims=True)
    bstd = np.sqrt(((blocks - bm) ** 2).mean(2))
    bmad = np.abs(blocks - bm).mean(2)
    t = np.arange(L, dtype=np.float64)
    tc = t - t.mean()
    den = (tc * tc).sum()
    slope = ((V - mu) * tc).sum(1) / den * (L - 1)
    halfdiff = (V[:, half:].mean(1) - V[:, :half].mean(1)) / sd[:, 0]
    zc = ((V[:, 1:] - mu) * (V[:, :-1] - mu) < 0).sum(1)
    ac1 = ((V[:, :-1] - mu) * (V[:, 1:] - mu)).sum(1) / (sd[:, 0] ** 2 * (L - 1))
    maxadd = np.abs(DD).max(1)
    return np.column_stack([
        top[:, 1], top[:, 0], az.mean(1),
        (Z > 3).sum(1), (Z < -3).sum(1), (az > 2.5).sum(1),
        D.mean(1), ad.mean(1), atop[:, 1], atop[:, 0],
        (ad > 2).sum(1), (ad > 4).sum(1),
        maxadd, zc, slope, halfdiff,
        bstd.max(1), bstd.min(1), np.log(bstd.max(1) / (bstd.min(1) + 1e-9)),
        bmad.max(1), ac1, maxadd / sd[:, 0],
    ])


def main():
    json.load(open(sys.argv[1]))  # card (bytes/classes asserted below via data)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, L = X.shape
    C = 2

    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(V)
    nf = F.shape[1]
    fm = F.mean(0)
    fsd = F.std(0)
    fsd = np.maximum(fsd, 1e-9)
    Xs = (F - fm) / fsd
    Xs = np.column_stack([Xs, np.ones(n)])    # last column = bias

    npos = max(int((y == 1).sum()), 1)
    nneg = max(int((y == 0).sum()), 1)
    s = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))

    reg = np.full(nf + 1, LAM)
    reg[nf] = 0.0
    w = np.zeros(nf + 1)
    eye = np.eye(nf + 1) * 1e-9
    for _ in range(ITERS):
        eta = Xs @ w
        p = 1.0 / (1.0 + np.exp(-eta))
        Wd = s * p * (1.0 - p)
        grad = Xs.T @ (s * (p - y)) + reg * w
        H = (Xs * Wd[:, None]).T @ Xs + reg[:, None] * np.diag(reg) + eye
        w -= np.linalg.solve(H, grad)

    # threshold tuning on the tuning split: last 20% of train rows, file order
    nt = n // 5
    sc = Xs[-nt:] @ w
    yy = y[-nt:]
    cand = np.unique(sc)
    ths = np.concatenate([[-1e18], (cand[:-1] + cand[1:]) / 2.0, [1e18]])
    best_t, best_a = 0.0, -1.0
    for t in ths:
        a = ((sc > t).astype(np.int64) == yy).mean()
        if a > best_a:
            best_a, best_t = a, t
    w[nf] -= best_t

    out = struct.pack("<4i", MAGIC, nf, C, L)
    out += w.astype("<f4").tobytes()
    out += fm.astype("<f4").tobytes()
    out += fsd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-ridge-logit infer: ./infer weights.bin in.rec N
 * Recomputes the 22 handcrafted features per 64-sample window (same order as train.py),
 * standardizes with stored feature means/stds, scores with the stored logistic weights,
 * and emits one byte: 1 if score > 0 else 0.
 * weights.bin: int32 magic 0x46474431, F, C(=2), L; float32 w[F], bias, fmu[F], fsd[F]. */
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

static double fmax2(double a, double b) { return a > b ? a : b; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46474431) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], L = hd[3];
    if (F != 22 || C != 2 || L < 8 || L % 4 != 0 ||
        nw != 16 + 4L * (F + 1 + 2 * F)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *bias = W + F, *fmu = bias + 1, *fsd = fmu + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * L);
    double *fe = malloc(sizeof(double) * F);
    int B = L / 4, half = L / 2;
    double tcden = 0.0;
    for (int i = 0; i < L; i++) { double tc = i - (L - 1) / 2.0; tcden += tc * tc; }

    for (long r = 0; r < N; r++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", r, k, L); return 3; }
        for (int i = 0; i < L; i++) v[i] = xi[i] * (8.0 / 255.0) - 4.0;

        double mean = 0.0;
        for (int i = 0; i < L; i++) mean += v[i];
        mean /= L;
        double var = 0.0;
        for (int i = 0; i < L; i++) { double d = v[i] - mean; var += d * d; }
        var /= L;
        double sd = var > 1e-12 ? var : 1e-12; sd = sd > 1e-12 ? sd : 1e-12; sd = sqrt(var); if (sd < 1e-6) sd = 1e-6;

        double m1z = -1e30, m2z = -1e30, saz = 0.0;
        int nzp3 = 0, nzm3 = 0, naz25 = 0;
        for (int i = 0; i < L; i++) {
            double az = fabs((v[i] - mean) / sd);
            saz += az;
            if (az > m1z) { m2z = m1z; m1z = az; } else if (az > m2z) m2z = az;
            double z = (v[i] - mean) / sd;
            if (z > 3.0) nzp3++;
            if (z < -3.0) nzm3++;
            if (az > 2.5) naz25++;
        }
        double meand = 0.0, saad = 0.0, m1d = -1e30, m2d = -1e30;
        int nad2 = 0, nad4 = 0, zc = 0;
        for (int i = 0; i < L - 1; i++) {
            double d = v[i + 1] - v[i], ad = fabs(d);
            meand += d; saad += ad;
            if (ad > m1d) { m2d = m1d; m1d = ad; } else if (ad > m2d) m2d = ad;
            if (ad > 2.0) nad2++;
            if (ad > 4.0) nad4++;
            double a = v[i] - mean, b = v[i + 1] - mean;
            if (a * b < 0.0) zc++;
        }
        meand /= L - 1; saad /= L - 1;
        double madd = 0.0;
        for (int i = 0; i < L - 2; i++) {
            double d2 = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]);
            if (d2 > madd) madd = d2;
        }
        double slope = 0.0;
        for (int i = 0; i < L; i++) slope += (v[i] - mean) * (i - (L - 1) / 2.0);
        slope = slope / tcden * (L - 1);
        double s1 = 0.0, s2 = 0.0;
        for (int i = 0; i < half; i++) s1 += v[i];
        for (int i = half; i < L; i++) s2 += v[i];
        double halfdiff = (s2 / (L - half) - s1 / half) / sd;

        double bstdmax = -1e30, bstdmin = 1e30, bmadmax = -1e30;
        for (int b = 0; b < 4; b++) {
            double mb = 0.0;
            for (int i = 0; i < B; i++) mb += v[b * B + i];
            mb /= B;
            double vs = 0.0, va = 0.0;
            for (int i = 0; i < B; i++) {
                double d = v[b * B + i] - mb;
                vs += d * d; va += fabs(d);
            }
            double st = sqrt(vs / B);
            if (st > bstdmax) bstdmax = st;
            if (st < bstdmin) bstdmin = st;
            if (va / B > bmadmax) bmadmax = va / B;
        }
        double acnum = 0.0;
        for (int i = 0; i < L - 1; i++) acnum += (v[i] - mean) * (v[i + 1] - mean);
        double ac1 = acnum / (sd * sd * (L - 1));

        fe[0] = m1z;  fe[1] = fmax2(m2z, 0.0);  fe[2] = saz / L;
        fe[3] = nzp3; fe[4] = nzm3;             fe[5] = naz25;
        fe[6] = meand; fe[7] = saad; fe[8] = m1d; fe[9] = fmax2(m2d, 0.0);
        fe[10] = nad2; fe[11] = nad4;
        fe[12] = madd; fe[13] = zc; fe[14] = slope; fe[15] = halfdiff;
        fe[16] = bstdmax; fe[17] = bstdmin; fe[18] = log(bstdmax / (bstdmin + 1e-9));
        fe[19] = bmadmax; fe[20] = ac1; fe[21] = madd / sd;

        double score = *bias;
        for (int f = 0; f < F; f++)
            score += W[f] * ((fe[f] - fmu[f]) / fsd[f]);
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```