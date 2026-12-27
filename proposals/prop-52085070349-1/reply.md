```hypothesis
Family "anomfeat-logistic": hand-built anomaly features + L2-regularized class-weighted logistic regression (IRLS, deterministic, no RNG).
The card says windows are noisy sinusoids and the 10% anomalies are exactly three kinds: a single spike (+-8 sd), a level shift (+6 sd), or a frequency change. So instead of learning filters from raw bytes (label-linear's 0.9595), compute features that directly expose each type: (1) residual vs a center-excluded 5-sample neighborhood mean -> max / top-4-mean / std of |residual| (spike); (2) best-split mean difference over splits 8..56 and last16-first16 mean gap (level shift); (3) second-difference energy per 16-sample quarter, log max/min ratio, zero-crossing-rate half difference, mean/max |second difference| (frequency change); plus squares of the strongest ones. 12 features, weighted Newton logistic: cheap in C (a few thousand simple ops/item, no matmul over 64x256 tables), and the features are near-sufficient statistics for the three injected anomaly types, so accuracy should clearly exceed linear. It fails to help if dev accuracy <= 0.9595 or if cost per item exceeds label-linear's ~2400 instructions.
```

```python
"""anomfeat-logistic: 12 hand-built anomaly features + class-weighted ridge logistic (IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features per 64-byte window (decoded v = x*8/255 - 4):
 0 max |residual| vs center-excluded 5-neighborhood mean (spike)
 1 mean of top-4 |residual|
 2 std of |residual|
 3 best-split |mean left - mean right|, splits 8..56 step 4 (level shift)
 4 |mean(v[48:64]) - mean(v[0:16])|
 5 log(max/min second-diff energy over four 16-sample quarters) (frequency change)
 6 |zero-crossing half 0 - half 1| of demeaned v
 7 mean |second difference|, 8 max |second difference|
 9-11 squares of features 0, 3, 5
Weights: int32 magic 0x31464541, F, 0, C=2; float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

F = 12
LAM = 1.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    N, n = V.shape
    idx = np.arange(n)
    nb = np.zeros_like(V)
    cnt = np.zeros(n)
    for off in (-2, -1, 1, 2):
        j = np.clip(idx + off, 0, n - 1)
        m = j != idx
        nb += np.where(m[None, :], V[:, j], 0.0)
        cnt += m
    r = V - nb / cnt
    a = np.abs(r)
    top4 = np.partition(a, n - 4, axis=1)[:, -4:].mean(1)
    sd_a = a.std(1)
    e = np.zeros_like(V)
    e[:, 1:-1] = V[:, 2:] - 2 * V[:, 1:-1] + V[:, :-2]
    seg = (e ** 2).reshape(N, 4, 16).sum(2)
    lr = np.log((seg.max(1) + 1e-12) / (seg.min(1) + 1e-12))
    meane = e.mean(1)
    maxe = e.max(1)
    cs = np.cumsum(V, axis=1)
    tot = cs[:, -1]
    bd = np.zeros(N)
    for s in range(8, 57, 4):
        d = np.abs(cs[:, s - 1] / s - (tot - cs[:, s - 1]) / (n - s))
        bd = np.maximum(bd, d)
    dm = V - V.mean(1, keepdims=True)
    ch = dm[:, 1:] * dm[:, :-1] < 0
    zcr = np.abs(ch[:, :31].sum(1) - ch[:, 31:].sum(1)).astype(np.float64)
    f5 = np.abs(V[:, 48:].mean(1) - V[:, 0:16].mean(1))
    amax = a.max(1)
    return np.column_stack([amax, top4, sd_a, bd, f5, lr, zcr, meane, maxe,
                            amax ** 2, bd ** 2, lr ** 2])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    Fx = features(V)
    n = len(y)
    mu = Fx.mean(0)
    sd = Fx.std(0)
    sd[sd == 0] = 1.0
    Z = (Fx - mu) / sd
    Z = np.hstack([Z, np.ones((n, 1))])
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    cw = np.where(y == 0, n / (2.0 * max(n0, 1)), n / (2.0 * max(n1, 1)))
    pen = np.array([LAM] * F + [1e-6])
    w = np.zeros(F + 1)
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        wv = cw * p * (1.0 - p) + 1e-9
        H = Z.T @ (Z * wv[:, None]) + np.diag(pen)
        g = Z.T @ (cw * (p - y)) + pen * w
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            pen *= 10.0
            continue
        wn = w - step
        done = np.max(np.abs(wn - w)) < 1e-11
        w = wn
        if done:
            break
    out = struct.pack("<4i", 0x31464541, F, 0, 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:F].astype("<f4").tobytes() + np.array([w[F]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomfeat-logistic: ./infer weights.bin in.rec N
 * Recomputes the 12 features of train.py per 64-byte record in double, applies the
 * exported standardization and logistic weights, emits class 1 iff score > 0.
 * Weights: int32 magic 0x31464541, F, 0, C=2; float32 mu[F], sd[F], w[F], b. */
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

static void feats(const unsigned char *xb, double *f) {
    double v[64], e[64], a[64], seg[4];
    double dm[64], cs[65];
    int i, j, s;
    for (i = 0; i < 64; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    /* residuals vs center-excluded 5-neighborhood mean */
    for (i = 0; i < 64; i++) {
        double sum = 0.0; int c = 0;
        for (j = i - 2; j <= i + 2; j++) {
            if (j < 0) j = 0; /* clamp like np.clip */
            if (j > 63) j = 63;
            if (j != i) { sum += v[j]; c++; }
            if (j >= i + 2) break;
        }
        a[i] = fabs(v[i] - sum / (c ? c : 1));
    }
    /* top-4 mean of |residual| by selection */
    double t4 = 0.0;
    for (int t = 0; t < 4; t++) {
        int bi = t;
        for (j = t + 1; j < 64; j++) if (a[j] > a[bi]) bi = j;
        double tmp = a[t]; a[t] = a[bi]; a[bi] = tmp;
        t4 += a[t];
    }
    double ma = 0.0, va = 0.0, amax = 0.0;
    for (i = 0; i < 64; i++) ma += a[i];
    ma /= 64.0;
    for (i = 0; i < 64; i++) { va += (a[i] - ma) * (a[i] - ma); if (a[i] > amax) amax = a[i]; }
    double sda = sqrt(va / 64.0);
    /* second differences */
    for (i = 0; i < 64; i++) e[i] = 0.0;
    for (i = 1; i < 63; i++) e[i] = v[i + 1] - 2.0 * v[i] + v[i - 1];
    for (s = 0; s < 4; s++) {
        double es = 0.0;
        for (i = s * 16; i < (s + 1) * 16; i++) es += e[i] * e[i];
        seg[s] = es;
    }
    double semax = seg[0], semin = seg[0];
    for (s = 1; s < 4; s++) { if (seg[s] > semax) semax = seg[s]; if (seg[s] < semin) semin = seg[s]; }
    double lr = log((semax + 1e-12) / (semin + 1e-12));
    double mae = 0.0, mxe = 0.0;
    for (i = 0; i < 64; i++) { mae += fabs(e[i]); if (fabs(e[i]) > mxe) mxe = fabs(e[i]); }
    mae /= 64.0;
    /* best split mean difference */
    cs[0] = v[0];
    for (i = 1; i < 64; i++) cs[i] = cs[i - 1] + v[i];
    double bd = 0.0;
    for (s = 8; s <= 56; s += 4) {
        double m1 = cs[s - 1] / s;
        double m2 = (cs[63] - cs[s - 1]) / (64 - s);
        double d = fabs(m1 - m2);
        if (d > bd) bd = d;
    }
    /* zero-crossing halves of demeaned v */
    double mv = cs[63] / 64.0;
    for (i = 0; i < 64; i++) dm[i] = v[i] - mv;
    int c0 = 0, c1 = 0;
    for (i = 1; i < 64; i++) {
        if (dm[i] * dm[i - 1] < 0) { if (i <= 31) c0++; else c1++; }
    }
    double zcr = fabs((double)c0 - (double)c1);
    double f5 = fabs(v[48] + v[49] + v[50] + v[51] + v[52] + v[53] + v[54] + v[55]
                   + v[56] + v[57] + v[58] + v[59] + v[60] + v[61] + v[62] + v[63]) / 16.0
              - fabs(0.0); /* placeholder replaced below */
    /* compute f5 exactly: |mean(last16) - mean(first16)| */
    double mlast = 0.0, mfirst = 0.0;
    for (i = 48; i < 64; i++) mlast += v[i];
    for (i = 0; i < 16; i++) mfirst += v[i];
    f5 = fabs(mlast / 16.0 - mfirst / 16.0);
    f[0] = amax;
    f[1] = t4 / 4.0;
    f[2] = sda;
    f[3] = bd;
    f[4] = f5;
    f[5] = lr;
    f[6] = zcr;
    f[7] = mae;
    f[8] = mxe;
    f[9] = amax * amax;
    f[10] = bd * bd;
    f[11] = lr * lr;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t h0 = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t Fv = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (h0 != 0x31464541 || Fv < 1 || Fv > 64 || C != 2 ||
        nw != 16 + 4L * (3 * Fv + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + Fv;
    const float *w = sd + Fv;
    const float *b = w + Fv;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[12], z = (double)*b;
        feats(xi, f);
        for (int t = 0; t < Fv && t < 12; t++) z += (double)w[t] * ((f[t] - (double)mu[t]) / (double)sd[t]);
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```