```hypothesis
Family: "label-featlin" — feature-engineered linear classifier for anomaly windows. Instead of learning raw-byte tables, train.py decodes the 64 bytes to signal values and computes 17 interpretable features that directly expose the three injected anomaly types: spikes (second-difference magnitude/count), level shifts (max |CUSUM| of the centred signal), and frequency changes (normalized DFT band powers, dominant-bin purity, high-band energy share, spectral entropy, and residual statistics after subtracting the dominant sinusoid). A deterministic logistic regression (full-batch Adam, zero init, no RNG) on standardized features then separates anomalous from normal windows. This should beat label-linear because the nonlinear feature maps (DFT, CUSUM, second differences) are hard for a per-byte lookup table to express from only ~360 positive examples. Falsification: if dev accuracy of the exported model is not above label-linear's on this card, the feature set is not capturing the anomaly types and the family should be dropped.
```

```python
"""Feature-engineered linear classifier ("label-featlin") for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per 64-sample window (decoded as v = x/255*8 - 4): mean, std, min, max; |dx| mean/max, dx std;
|d2x| mean/max, count(|d2x| > 1.5); max |CUSUM| of centred signal; DFT (k = 1..32) dominant-bin purity,
dominant bin index, high-band (k >= 8) energy share, spectral entropy; residual std and max |resid| after
removing the dominant sinusoid. Logistic regression (2 classes), full-batch Adam, L2.
Weights file: int32 magic 0x41464C31, F (features), C (classes); float32 mu[F], isd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x41464C31
STEPS, LR, L2 = 4000, 0.05, 1e-4
K_BANDS = 32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    v = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = v.shape[0]
    t = np.arange(64.0)
    ang = 2.0 * np.pi * np.outer(np.arange(1, K_BANDS + 1), t) / 64.0
    COS, SIN = np.cos(ang), np.sin(ang)
    cs, sn = v @ COS.T, v @ SIN.T
    p = cs * cs + sn * sn
    tot = np.maximum(p.sum(1), 1e-12)
    dom = p.argmax(1)
    ar = np.arange(n)
    pr = p / tot[:, None]
    a = cs[ar, dom] * 2.0 / 64.0
    b = sn[ar, dom] * 2.0 / 64.0
    kk = dom
    rec = a[:, None] * COS[kk] + b[:, None] * SIN[kk]
    res = v - rec
    dx = np.diff(v, axis=1)
    d2 = np.diff(dx, axis=1)
    S = np.cumsum(v - v.mean(1, keepdims=True), axis=1)
    return np.column_stack([
        v.mean(1), v.std(1), v.min(1), v.max(1),
        np.abs(dx).mean(1), np.abs(dx).max(1), dx.std(1),
        np.abs(d2).mean(1), np.abs(d2).max(1), (np.abs(d2) > 1.5).sum(1).astype(np.float64),
        np.abs(S).max(1),
        p[ar, dom] / tot, dom + 1.0, p[:, 7:].sum(1) / tot,
        -(pr * np.log(pr + 1e-12)).sum(1),
        res.std(1), np.abs(res).max(1),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, nf = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s = s - s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    isd = 1.0 / sd
    out = struct.pack("<3i", MAGIC, nf, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin infer: ./infer weights.bin in.rec N
 * Recomputes the 17 anomaly features per 64-byte window (see train.py) in double precision,
 * then applies a linear softmax and writes the argmax class byte per record.
 * Weights: int32 magic 0x41464C31, F, C; float32 mu[F], isd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define KB 32
#define NF 17
#define MAGIC 0x41464C31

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

static double COS[KB][D], SIN[KB][D];

static void init_tables(void) {
    for (int k = 0; k < KB; k++)
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * (k + 1) * t / D;
            COS[k][t] = cos(a); SIN[k][t] = sin(a);
        }
}

static void features(const unsigned char *xb, double *F) {
    double v[D], dx[D - 1], d2[D - 2], cs[KB], sn[KB], p[KB];
    double mean = 0.0;
    for (int t = 0; t < D; t++) { v[t] = xb[t] / 255.0 * 8.0 - 4.0; mean += v[t]; }
    mean /= D;
    double var = 0.0, mn = v[0], mx = v[0];
    for (int t = 0; t < D; t++) {
        double e = v[t] - mean; var += e * e;
        if (v[t] < mn) mn = v[t];
        if (v[t] > mx) mx = v[t];
    }
    double sdv = sqrt(var / D);
    for (int t = 0; t < D - 1; t++) dx[t] = v[t + 1] - v[t];
    for (int t = 0; t < D - 2; t++) d2[t] = dx[t + 1] - dx[t];
    double adm = 0, adx = 0, dxm = 0, dxv = 0;
    for (int t = 0; t < D - 1; t++) {
        double a = fabs(dx[t]); adm += a; if (a > adx) adx = a;
        dxm += dx[t]; dxv += dx[t] * dx[t];
    }
    adm /= D - 1; dxm /= D - 1;
    dxv = sqrt(dxv / (D - 1) - dxm * dxm);
    double a2m = 0, a2x = 0; int cnt2 = 0;
    for (int t = 0; t < D - 2; t++) {
        double a = fabs(d2[t]); a2m += a; if (a > a2x) a2x = a;
        if (a > 1.5) cnt2++;
    }
    a2m /= D - 2;
    double cus = 0, cusmax = 0;
    for (int t = 0; t < D; t++) { cus += v[t] - mean; if (fabs(cus) > cusmax) cusmax = fabs(cus); }
    for (int k = 0; k < KB; k++) {
        double c = 0, s = 0;
        for (int t = 0; t < D; t++) { c += v[t] * COS[k][t]; s += v[t] * SIN[k][t]; }
        cs[k] = c; sn[k] = s; p[k] = c * c + s * s;
    }
    double tot = 0, hi = 0, ent = 0;
    int dom = 0;
    for (int k = 0; k < KB; k++) {
        tot += p[k];
        if (p[k] > p[dom]) dom = k;
        if (k >= 7) hi += p[k];
    }
    for (int k = 0; k < KB; k++) {
        double pr = p[k] / tot;
        ent -= pr * log(pr + 1e-12);
    }
    double a = cs[dom] * 2.0 / D, b = sn[dom] * 2.0 / D;
    double rsum = 0, rmax = 0, rmaxv = 0;
    for (int t = 0; t < D; t++) {
        double r = v[t] - a * COS[dom][t] - b * SIN[dom][t];
        rsum += r * r;
        if (fabs(r) > rmax) rmax = fabs(r);
        rmaxv += r;
    }
    double rmu = rmaxv / D;
    double rsd = sqrt(rsum / D - rmu * rmu);
    F[0] = mean; F[1] = sdv; F[2] = mn; F[3] = mx;
    F[4] = adm; F[5] = adx; F[6] = dxv;
    F[7] = a2m; F[8] = a2x; F[9] = (double)cnt2;
    F[10] = cusmax;
    F[11] = p[dom] / tot; F[12] = (double)(dom + 1); F[13] = hi / tot;
    F[14] = ent;
    F[15] = rsd; F[16] = rmax;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    init_tables();
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F != NF || C != 2 || nw != 12 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *isd = mu + F;
    const float *W = isd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[NF];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, fv);
        double s0 = b[0], s1 = b[1];
        for (int j = 0; j < F; j++) {
            double z = (fv[j] - (double)mu[j]) * (double)isd[j];
            s0 += z * (double)W[j * C];
            s1 += z * (double)W[j * C + 1];
        }
        best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```