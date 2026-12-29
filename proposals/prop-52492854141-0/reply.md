```hypothesis
Family: featresid — hand-crafted residual/shape features + small ReLU MLP. From each 64-byte window I decode the sinusoid and compute 17 cheap features: mean/std/min/max, max/min residual to a running median-of-3 (catches the ±8sd spike), max |mean(left)-mean(right)| over split points and its location (catches level shifts), zero-crossing counts and lag-1 products in each half plus half stds (catches frequency changes). A 17→16→2 ReLU MLP trained with Adam on these features should separate the three injected anomaly types from clean sinusoids far better than per-byte lookup tables, because the features are almost linearly sufficient for the injected anomalies. Cost is a few hundred doubles of feature math plus ~300 multiply-adds, so a few thousand instructions per item — far below label-linear's cost and near the spec/featlog frontier. Falsification: if dev accuracy stays ≤ ~0.97 (label-linear level) or the features miss one anomaly type, the family fails.
```

```python
"""featresid: hand-crafted residual/shape features + small ReLU MLP for label tasks
with fixed-size byte items. Trains on features of the decoded samples; infer.c
recomputes the same features and runs the network.
Weights: int32 magic 0x31525446, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H],
W2[H][C], b2[C].
python3 -s -P train.py card.json train.in train.key weights.bin (deterministic, seed 1)
"""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31525446  # "FTR1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    """17 features per row of uint8 samples, decoded as x = b*8/255 - 4."""
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[1]
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    mn = X.min(axis=1)
    mx = X.max(axis=1)
    # residual to running median-of-3 (spike detector)
    med3 = np.median(np.stack([X[:, :-2], X[:, 1:-1], X[:, 2:]], axis=0), axis=0)
    r = X[:, 1:-1] - med3
    rmax, rmin = r.max(axis=1), r.min(axis=1)
    # first differences
    d = np.diff(X, axis=1)
    dmax, dmin = d.max(axis=1), d.min(axis=1)
    dstd = d.std(axis=1)
    # best level shift over candidate splits 4..60
    c = np.cumsum(X, axis=1)
    tot = c[:, -1]
    s = np.arange(4, n - 3)
    L = c[:, s - 1] / s
    R = (tot[:, None] - c[:, s - 1]) / (n - s)
    dd = np.abs(L - R)
    shiftmax = dd.max(axis=1)
    shiftarg = dd.argmax(axis=1) / float(len(s) - 1)
    # zero crossings around the global mean, per half
    cen = X - mean[:, None]
    ch = cen[:, 1:] * cen[:, :-1] < 0
    zc1 = ch[:, :n // 2 - 1].sum(axis=1).astype(np.float64)
    zc2 = ch[:, n // 2:].sum(axis=1).astype(np.float64)
    # lag-1 products per half
    p1 = (X[:, :n // 2 - 1] * X[:, 1:n // 2]).mean(axis=1)
    p2 = (X[:, n // 2:-1] * X[:, n // 2 + 1:]).mean(axis=1)
    s1 = X[:, :n // 2].std(axis=1)
    s2 = X[:, n // 2:].std(axis=1)
    return np.stack([mean, std, mn, mx, rmax, rmin, dmax, dmin, dstd,
                     shiftmax, shiftarg, zc1, zc2, p1, p2, s1, s2], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    A = feats(Xb)
    F = A.shape[1]
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((A - mu) / sd).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    pw = math.sqrt(max(1.0, (y == 0).sum()) / max(1, (y == 1).sum()))
    wsamp = np.where(y == 1, pw, 1.0).astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy, ww = Z[idx], y[idx], wsamp[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * ww[:, None] / ww.sum()).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featresid: recompute the 17 features of a 64-byte window and run the small MLP.
 * ./infer weights.bin in.rec N  (output: one byte, the argmax class, first max wins)
 * Weights: int32 magic, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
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

#define D 64
#define NF 17

static void features(const unsigned char *bytes, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = bytes[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, var = 0, mn = 1e30, mx = -1e30;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    for (int i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= D;
    for (int i = 0; i < D; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    double rmax = -1e30, rmin = 1e30;
    for (int i = 1; i < D - 1; i++) {
        double a = x[i - 1], b = x[i], c = x[i + 1];
        double lo = a < b ? a : b, hi = a < b ? b : a;
        double m = (lo > c) ? lo : ((hi < c) ? hi : c); /* median of 3 */
        double r = x[i] - m;
        if (r > rmax) rmax = r;
        if (r < rmin) rmin = r;
    }
    double d[63], dmax = -1e30, dmin = 1e30, dsum = 0, dvar = 0;
    for (int i = 0; i < D - 1; i++) {
        d[i] = x[i + 1] - x[i];
        if (d[i] > dmax) dmax = d[i];
        if (d[i] < dmin) dmin = d[i];
        dsum += d[i];
    }
    double dm = dsum / (D - 1);
    for (int i = 0; i < D - 1; i++) dvar += (d[i] - dm) * (d[i] - dm);
    dvar /= (D - 1);
    double csum[D], tot;
    csum[0] = x[0];
    for (int i = 1; i < D; i++) csum[i] = csum[i - 1] + x[i];
    tot = csum[D - 1];
    double smax = 0; int sarg = 0, ns = 0;
    for (int s = 4; s <= 60; s++, ns++) {
        double L = csum[s - 1] / s;
        double R = (tot - csum[s - 1]) / (D - s);
        double dd = fabs(L - R);
        if (dd > smax) { smax = dd; sarg = ns; }
    }
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i < 31; i++) if ((x[i] - mean) * (x[i + 1] - mean) < 0) zc1++;
    for (int i = 32; i < 63; i++) if ((x[i] - mean) * (x[i + 1] - mean) < 0) zc2++;
    double p1 = 0, p2 = 0, s1v = 0, s2v = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < 31; i++) p1 += x[i] * x[i + 1];
    p1 /= 31.0;
    for (int i = 32; i < 63; i++) p2 += x[i] * x[i + 1];
    p2 /= 31.0;
    for (int i = 0; i < 32; i++) m1 += x[i];
    m1 /= 32.0;
    for (int i = 0; i < 32; i++) s1v += (x[i] - m1) * (x[i] - m1);
    s1v = sqrt(s1v / 32.0);
    for (int i = 32; i < 64; i++) m2 += x[i];
    m2 /= 32.0;
    for (int i = 32; i < 64; i++) s2v += (x[i] - m2) * (x[i] - m2);
    s2v = sqrt(s2v / 32.0);
    f[0] = mean; f[1] = sqrt(var); f[2] = mn; f[3] = mx;
    f[4] = rmax; f[5] = rmin; f[6] = dmax; f[7] = dmin; f[8] = sqrt(dvar);
    f[9] = smax; f[10] = (double)sarg / 56.0;
    f[11] = (double)zc1; f[12] = (double)zc2;
    f[13] = p1; f[14] = p2; f[15] = s1v; f[16] = s2v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31525446) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != NF || C < 1 || C > 256 || H < 1 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], z[NF], acc[H], s[C];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) z[j] = sd[j] > 0.0f ? (f[j] - mu[j]) / sd[j] : 0.0;
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += z[j] * W1[(long)j * H + h];
            acc[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            for (int h = 0; h < H; h++) v += acc[h] * W2[(long)h * C + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```