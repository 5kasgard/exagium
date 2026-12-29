```hypothesis
Family: label-anofeat — deterministic anomaly hand-crafted features (mean/std, jump and curvature statistics, block/split mean shifts, half-window roughness and sign-change asymmetry, 7-tap residual, lag-1 autocorrelation) scored by a balanced logistic regression.
Why: the three injected anomaly types (±8 sd spike, +6 sd level shift, frequency change) are each directly captured by a dedicated feature (max |2nd diff|, split-mean deviation, half-window roughness/sign-change asymmetry), so a 17-dim linear model on physical units should separate far better than 64 z-scored raw bytes in label-linear, at ~100x lower infer cost (17 features vs 64x256 table lookups).
Trained deterministically (seed 1, full-batch Adam, fixed epochs) so reproduce gives byte-identical weights; weights are float64 mu/sd/w/b.
Failure signature: if dev accuracy of label-anofeat ≤ label-linear (or feature parity between Python and C breaks, scoring ~50%), the hand-crafted features do not generalize to the held-back generator and the family should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (17, computed on physical samples v = byte/255*8-4): mean, std, mean|d1|, max|d1|, max|d2|,
max|v-mean|, |mean(first32)-mean(last32)|, max 8-block mean deviation, |sign-change asymmetry|,
|log var(d1) ratio halves|, max |v - 7-tap running mean|, max split-mean deviation (16/32/48),
|mean|d1| halves diff|, min, max, range, lag-1 autocorrelation.
Weights: int32 magic 0x314F4E41, F, 2, 0; float64 mu[F], sd[F], w[F], bias."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 3000, 0.05, 1e-3
MAGIC = 0x314F4E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n = V.shape[0]
    m = V.mean(1)
    s = V.std(1)
    d1 = np.diff(V, axis=1)
    d2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    F = [m, s]
    F.append(np.abs(d1).mean(1))
    F.append(np.abs(d1).max(1))
    F.append(np.abs(d2).max(1))
    F.append(np.abs(V - m[:, None]).max(1))
    F.append(np.abs(V[:, :32].mean(1) - V[:, 32:].mean(1)))
    blocks = V.reshape(n, 8, 8).mean(2)
    F.append(np.abs(blocks - m[:, None]).max(1))
    scA = (d1[:, 1:32] * d1[:, :31] < 0).sum(1)
    scB = (d1[:, 32:] * d1[:, 31:62] < 0).sum(1)
    F.append(np.abs(scA - scB).astype(np.float64))
    v1 = d1[:, :31].var(1)
    v2 = d1[:, 31:].var(1)
    F.append(np.abs(np.log((v1 + 1e-9) / (v2 + 1e-9))))
    cs = np.zeros((n, 65))
    cs[:, 1:] = np.cumsum(V, axis=1)
    w7 = (cs[:, 7:65] - cs[:, :58]) / 7.0
    F.append(np.abs(V[:, 3:61] - w7).max(1))
    c = cs[:, 64]
    sp = []
    for k in (16, 32, 48):
        pre = cs[:, k] / k
        post = (c - cs[:, k]) / (64 - k)
        sp.append(np.abs(pre - post))
    F.append(np.maximum(np.maximum(sp[0], sp[1]), sp[2]))
    F.append(np.abs(np.abs(d1[:, :32]).mean(1) - np.abs(d1[:, 32:]).mean(1)))
    F.append(V.min(1))
    F.append(V.max(1))
    F.append(V.max(1) - V.min(1))
    num = ((V[:, :-1] - m[:, None]) * (V[:, 1:] - m[:, None])).sum(1) / 63.0
    F.append(num / (s * s + 1e-12))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(V)
    mu = F.mean(0)
    sd = np.maximum(F.std(0), 1e-12)
    Z = (F - mu) / sd
    n = len(y)
    npos = max((y == 1).sum(), 1)
    nneg = max(n - (y == 1).sum(), 1)
    sw = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    sws = sw.sum()
    p = Z.shape[1]
    th = np.zeros(p)
    tb = 0.0
    mth = np.zeros(p); vth = np.zeros(p); mb = 0.0; vb = 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, EPOCHS + 1):
        z = 1.0 / (1.0 + np.exp(-(Z @ th + tb)))
        r = sw * (z - y)
        gth = Z.T @ r / sws + L2 * th
        gb = r.sum() / sws
        mth = b1 * mth + (1 - b1) * gth
        vth = b2 * vth + (1 - b2) * gth * gth
        mb = b1 * mb + (1 - b1) * gb
        vb = b2 * vb + (1 - b2) * gb * gb
        th -= LR * (mth / (1 - b1 ** t)) / (np.sqrt(vth / (1 - b2 ** t)) + eps)
        tb -= LR * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    out = struct.pack("<4i", MAGIC, p, 2, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + th.astype("<f8").tobytes()
    out += struct.pack("<d", tb)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x314F4E41, F features, float64 mu/sd/w/bias), computes the same
 * 17 hand-crafted features per 64-byte record in double, scores linearly, emits 0/1. */
#include <math.h>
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

static void features(const unsigned char *xb, double *f) {
    double v[64], d1[63], d2[62];
    for (int i = 0; i < 64; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    double m = 0.0;
    for (int i = 0; i < 64; i++) m += v[i];
    m /= 64.0;
    double s = 0.0;
    for (int i = 0; i < 64; i++) s += (v[i] - m) * (v[i] - m);
    s = sqrt(s / 64.0);
    for (int i = 0; i < 63; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < 62; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, mn = v[0], mx = v[0];
    for (int i = 0; i < 63; i++) {
        double q = fabs(d1[i]); a1 += q; if (q > a2) a2 = q;
    }
    a1 /= 63.0;
    for (int i = 0; i < 62; i++) { double q = fabs(d2[i]); if (q > a3) a3 = q; }
    for (int i = 0; i < 64; i++) {
        double q = fabs(v[i] - m); if (q > a4) a4 = q;
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < 32; i++) { h1 += v[i]; h2 += v[i + 32]; }
    h1 /= 32.0; h2 /= 32.0;
    double f7 = 0.0;
    for (int b = 0; b < 8; b++) {
        double bm = 0.0;
        for (int i = 0; i < 8; i++) bm += v[b * 8 + i];
        bm /= 8.0;
        double q = fabs(bm - m); if (q > f7) f7 = q;
    }
    int scA = 0, scB = 0;
    for (int i = 0; i < 31; i++) if (d1[i] * d1[i + 1] < 0) scA++;
    for (int i = 31; i < 62; i++) if (d1[i] * d1[i + 1] < 0) scB++;
    double v1 = 0.0, v2 = 0.0, m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 31; i++) m1 += d1[i];
    m1 /= 31.0;
    for (int i = 0; i < 31; i++) v1 += (d1[i] - m1) * (d1[i] - m1);
    v1 /= 31.0;
    for (int i = 31; i < 63; i++) m2 += d1[i];
    m2 /= 32.0;
    for (int i = 31; i < 63; i++) v2 += (d1[i] - m2) * (d1[i] - m2);
    v2 /= 32.0;
    double f9 = fabs(log((v1 + 1e-9) / (v2 + 1e-9)));
    double run = 0.0, f10 = 0.0;
    for (int i = 0; i < 7; i++) run += v[i];
    for (int j = 0; j < 58; j++) {
        double w7 = run / 7.0;
        double q = fabs(v[j + 3] - w7);
        if (q > f10) f10 = q;
        if (j + 7 < 64) run += v[j + 7] - v[j];
    }
    double cum = 0.0, pre[64];
    for (int i = 0; i < 64; i++) { cum += v[i]; pre[i] = cum; }
    double f11 = 0.0;
    int ks[3] = {16, 32, 48};
    for (int t = 0; t < 3; t++) {
        int k = ks[t];
        double p = pre[k - 1] / k;
        double q = fabs(p - (cum - pre[k - 1]) / (64 - k));
        if (q > f11) f11 = q;
    }
    double r1 = 0.0;
    for (int i = 0; i < 32; i++) r1 += fabs(d1[i]);
    r1 /= 32.0;
    double r2 = 0.0;
    for (int i = 32; i < 63; i++) r2 += fabs(d1[i]);
    r2 /= 31.0;
    double num = 0.0;
    for (int i = 0; i < 63; i++) num += (v[i] - m) * (v[i + 1] - m);
    num /= 63.0;
    f[0] = m; f[1] = s; f[2] = a1; f[3] = a2; f[4] = a3; f[5] = a4;
    f[6] = fabs(h1 - h2); f[7] = f7; f[8] = fabs((double)(scA - scB));
    f[9] = f9; f[10] = f10; f[11] = f11; f[12] = fabs(r1 - r2);
    f[13] = mn; f[14] = mx; f[15] = mx - mn; f[16] = num / (s * s + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x4F || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t Fv, Cv, pad;
    memcpy(&Fv, wb + 4, 4); memcpy(&Cv, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (Cv != 2 || Fv != 17 || pad != 0 || nw != 16 + 8L * (3L * Fv + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + Fv;
    const double *W = sd + Fv;
    double bias;
    memcpy(&bias, W + Fv, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[17];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double sc = bias;
        for (int j = 0; j < Fv; j++) sc += W[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```