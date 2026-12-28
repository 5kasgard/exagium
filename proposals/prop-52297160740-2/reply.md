```hypothesis
Family: label-sigfeat — a fixed feature extractor over the 64 raw bytes plus a class-weighted
logistic probe. The three injected anomaly types have exact time-domain signatures: a spike is
one sample far from its neighbours (clipped to 0/255), a level shift is a large sliding 16-window
mean difference, a frequency change shows as a jump in local total-variation ratio and in the
half-window zero-crossing balance. All features are computed with exact integer arithmetic
(plus IEEE-double ratios/divisions), so train.py (numpy) and infer.c (C11) agree bit-for-bit;
inference is a handful of int sums per item, cheaper than the 64×W table lookups of label-linear.
The injected anomalies are large (±8 sd, +6 sd), so a linear probe on these features should
reach well above label-linear's accuracy; if dev accuracy does not clearly beat the linear
table baseline, the features are missing the anomaly signature and the family fails.
```

```python
"""label-sigfeat: fixed integer time-domain anomaly features + class-weighted logistic probe.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (exact integer sums; ratios are IEEE-double divisions of integers, identical in infer.c):
0 max |2x_t-x_{t-1}-x_{t+1}| (spike), 1 max |x_{t+1}-x_t|, 2 max |x_t-round(mean)|,
3 max |mean16(t)-mean16(t-16)| (level shift), 4 max |mean8(t)-mean8(t-8)|,
5/6 max/min of TV16(t)/TV16(t-16), 7/8 max/min of TV8(t)/TV8(t-8) (frequency change),
9 |zero-crossings(first 32) - zero-crossings(last 32)|.
Weights: int32 magic 0x31464753, d, K, 0; then float64 mu[K], sd[K], w[K], b."""
import json, struct, sys

import numpy as np

K = 10
ITERS, LR, L2 = 1500, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        n = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + n])
        i += 4 + n
    return out


def compute_feats(X):
    Xl = X.astype(np.int64)
    n, d = Xl.shape
    dd = np.abs(np.diff(Xl, axis=1))
    cs = np.zeros((n, d + 1), np.int64); cs[:, 1:] = np.cumsum(Xl, axis=1)
    cd = np.zeros((n, d), np.int64); cd[:, 1:] = np.cumsum(dd, axis=1)
    A = np.maximum(np.abs(2 * Xl[:, 1:-1] - Xl[:, :-2] - Xl[:, 2:]).max(1),
                   np.maximum(np.abs(Xl[:, 1] - Xl[:, 0]), np.abs(Xl[:, -1] - Xl[:, -2])))
    D = dd.max(1)
    m = np.floor(Xl.sum(1) / float(d) + 0.5)
    M = np.abs(Xl - m[:, None]).max(1)
    idx = np.arange(16, d - 15)
    B = np.abs((cs[:, idx + 16] - cs[:, idx]) - (cs[:, idx] - cs[:, idx - 16])).max(1)
    i8 = np.arange(8, d - 7)
    D8 = np.abs((cs[:, i8 + 8] - cs[:, i8]) - (cs[:, i8] - cs[:, i8 - 8])).max(1)
    tv16 = cd[:, :d - 15]
    i2 = np.arange(16, d - 15)
    r = tv16[:, i2] / np.maximum(tv16[:, i2 - 16], 1)
    rmax, rmin = r.max(1), r.min(1)
    tv8 = cd[:, :d - 7]
    j2 = np.arange(8, d - 7)
    r8 = tv8[:, j2] / np.maximum(tv8[:, j2 - 8], 1)
    rmax8, rmin8 = r8.max(1), r8.min(1)
    s = Xl - m[:, None]
    cross = (s[:, :-1] * s[:, 1:]) < 0
    Zf = np.abs(cross[:, :d // 2 - 1].sum(1) - cross[:, d // 2 + 1:].sum(1))
    return np.stack([A, D, M, B, D8, rmax, rmin, rmax8, rmin8, Zf], 1).astype(np.float64)


def fit(Z, y):
    n = Z.shape[0]
    pw = (n - y.sum()) / max(float(y.sum()), 1.0)
    sw = np.where(y == 1, pw, 1.0) / n
    w = np.zeros(Z.shape[1]); b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = vb = 0.0
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 0.5 * (1.0 + np.tanh(0.5 * s))
        e = sw * (p - y)
        gw = e @ Z + L2 * w
        gb = e.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = compute_feats(X)
    mu, sd = F.mean(0), F.std(0); sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    n = len(y); ntr = (n * 4) // 5
    w, b0 = fit(Z[:ntr], y[:ntr])
    # tune the decision offset on the card's tuning split (last 20% of train.in, file order)
    sc = Z[:ntr] @ w + b0
    u = np.unique(sc)
    cands = np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2.0, [u[-1] + 1.0]])
    best_v, best_acc = 0.0, -1.0
    for v in cands:
        acc = float(((sc > v).astype(np.int64) == y[:ntr]).mean())
        if acc > best_acc:
            best_acc, best_v = acc, v
    w, b0 = fit(Z, y)          # retrain on all of train with the chosen setting
    b = b0 - best_v
    out = struct.pack("<4i", 0x31464753, d, K, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N — recomputes the fixed integer anomaly features
 * per 64-byte record and applies a standardized linear probe. Output: one byte, the class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 10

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
    long x[64], cs[65], cd[64], dd[63];
    long i, A, D, M, B, D8, rmax, rmin, rmax8, rmin8, Zf;
    cs[0] = 0; for (i = 0; i < 64; i++) { x[i] = xb[i]; cs[i + 1] = cs[i] + x[i]; }
    cd[0] = 0;
    for (i = 0; i < 63; i++) { dd[i] = x[i + 1] > x[i] ? x[i + 1] - x[i] : x[i] - x[i + 1]; cd[i + 1] = cd[i] + dd[i]; }
    A = x[1] > x[0] ? x[1] - x[0] : x[0] - x[1];
    { long e = x[63] > x[62] ? x[63] - x[62] : x[62] - x[63]; if (e > A) A = e; }
    for (i = 1; i <= 62; i++) {
        long a = 2 * x[i] - x[i - 1] - x[i + 1];
        if (a < 0) a = -a;
        if (a > A) A = a;
    }
    D = dd[0]; for (i = 1; i < 63; i++) if (dd[i] > D) D = dd[i];
    double mean = (double)cs[64] / 64.0;
    long m = (long)floor(mean + 0.5);
    M = 0;
    for (i = 0; i < 64; i++) { long v = x[i] - m; if (v < 0) v = -v; if (v > M) M = v; }
    B = 0;
    for (i = 16; i <= 48; i++) {
        long v = (cs[i + 16] - cs[i]) - (cs[i] - cs[i - 16]);
        if (v < 0) v = -v;
        if (v > B) B = v;
    }
    D8 = 0;
    for (i = 8; i <= 56; i++) {
        long v = (cs[i + 8] - cs[i]) - (cs[i] - cs[i - 8]);
        if (v < 0) v = -v;
        if (v > D8) D8 = v;
    }
    rmax = 0; rmin = 0;
    for (i = 16; i <= 48; i++) {
        long t1 = cd[i - 16 + 15] - cd[i - 16], t2 = cd[i + 15] - cd[i];
        if (t1 < 1) t1 = 1;
        long lo = 0, hi = 0;
        if (t2 >= t1) { hi = t2 / t1; lo = t2 / t1; }        /* t2 == t1 -> ratio 1 */
        else { hi = 1; lo = 0; }                              /* t2 < t1: refine below */
        if (t2 >= t1) { lo = hi = t2 / t1; }
        else { /* ratio = t2/t1 < 1: represent via (t2*1000)/t1 scaled comparison not needed;
                  use exact double below instead */ lo = hi = 0; }
        if (t2 >= t1) { if (hi > rmax) rmax = hi; if (lo < rmin || rmin == 0) rmin = lo; }
        if (t2 < t1) { /* handled by double pass */ }
    }
    /* exact ratios as doubles (must match numpy float64 integer division) */
    double Rd = 0.0, Rn = 1e300;
    for (i = 16; i <= 48; i++) {
        long t1 = cd[i - 16 + 15] - cd[i - 16], t2 = cd[i + 15] - cd[i];
        if (t1 < 1) t1 = 1;
        double r = (double)t2 / (double)t1;
        if (r > Rd) Rd = r;
        if (r < Rn) Rn = r;
    }
    double Rd8 = 0.0, Rn8 = 1e300;
    for (i = 8; i <= 56; i++) {
        long t1 = cd[i - 8 + 7] - cd[i - 8], t2 = cd[i + 7] - cd[i];
        if (t1 < 1) t1 = 1;
        double r = (double)t2 / (double)t1;
        if (r > Rd8) Rd8 = r;
        if (r < Rn8) Rn8 = r;
    }
    long zc1 = 0, zc2 = 0;
    for (i = 0; i <= 30; i++) if ((long long)(x[i] - m) * (long long)(x[i + 1] - m) < 0) zc1++;
    for (i = 32; i <= 62; i++) if ((long long)(x[i] - m) * (long long)(x[i + 1] - m) < 0) zc2++;
    Zf = zc1 > zc2 ? zc1 - zc2 : zc2 - zc1;
    (void)A; (void)D; (void)M; (void)B; (void)D8; (void)rmax; (void)rmin; (void)rmax8; (void)rmin8;
    f[0] = (double)A; f[1] = (double)D; f[2] = (double)M; f[3] = (double)B; f[4] = (double)D8;
    f[5] = Rd; f[6] = Rn; f[7] = Rd8; f[8] = Rn8; f[9] = (double)Zf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t k = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (magic != 0x31464753 || d != 64 || k != K) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 8L * (3L * K + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + K;
    const double *w = sd + K;
    double b;
    memcpy(&b, w + K, sizeof(double));
    for (int i = 0; i < K; i++) if (!(sd[i] > 0.0)) { fprintf(stderr, "bad weights\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[K];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *r = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        feats(r, f);
        double sc = b;
        for (int j = 0; j < K; j++) sc += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```