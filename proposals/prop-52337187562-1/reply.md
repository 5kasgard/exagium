```hypothesis
Family: "ano-harmonic-mlp" — a hand-crafted spectral/structural feature extractor + small ReLU MLP.
Each 64-byte window is decoded to doubles and reduced to 17 deterministic features computed with fixed
op order: level stats, best split-point mean shift (level shift), median-filter(5) residual stats
(single spike), max first/second differences, and a 31-bin DFT (top-k index, energy ratios, residual
rms after removing the top-1 and top-2 sinusoids — frequency change spreads energy). The DFT twiddle
table is computed in train.py and stored in weights.bin so C and Python use identical constants.
The anomalies are large (±8 sd spike, +6 sd shift, freq change), so these features should separate
them almost linearly; a 16-unit MLP on z-scored features should beat label-linear's raw-byte table
on accuracy at similar or lower cost (~DFT 2k mults + tiny MLP per item). Failure signal: dev
accuracy at or below label-linear, or the C/Python feature mismatch driving accuracy to the floor.
```

```python
"""ano-harmonic-mlp: spectral/structural features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Feature extraction uses plain Python float loops in a fixed order; the DFT twiddle table is stored in
weights.bin so infer.c uses bit-identical constants.
weights.bin: int32 magic 0x414E4F31, d, F, H, C; then float64 CT[2*d*K] (K=d/2-1), mu[F], sd[F],
W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, EPOCHS, BATCH, LR, L2 = 1, 16, 150, 128, 3e-3, 1e-4
F = 17
MAGIC = 0x414E4F31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(b, d, K, CT):
    y = [b[i] * (8.0 / 255.0) - 4.0 for i in range(d)]
    mean = 0.0
    for v in y:
        mean += v
    mean /= d
    var = 0.0
    for v in y:
        var += (v - mean) * (v - mean)
    sd = math.sqrt(var / d)
    s1 = 0.0
    for i in range(d // 2):
        s1 += y[i]
    s2 = 0.0
    for i in range(d // 2, d):
        s2 += y[i]
    halfdiff = s2 / (d - d // 2) - s1 / (d // 2)
    pre = [0.0] * (d + 1)
    for i in range(d):
        pre[i + 1] = pre[i] + y[i]
    maxsplit = 0.0
    for s in range(1, d):
        dd = (pre[d] - pre[s]) / (d - s) - pre[s] / s
        if dd < 0.0:
            dd = -dd
        if dd > maxsplit:
            maxsplit = dd
    rmax, rmin, sabs, maxabs, amax = -1e30, 1e30, 0.0, 0.0, 0
    for i in range(d):
        lo = i - 2 if i >= 2 else 0
        hi = i + 3 if i + 3 <= d else d
        w = sorted(y[lo:hi])
        med = w[(hi - lo) // 2]
        r = y[i] - med
        if r > rmax:
            rmax = r
        if r < rmin:
            rmin = r
        a = r if r >= 0.0 else -r
        sabs += a
        if a > maxabs:
            maxabs = a
            amax = i
    meanabs = sabs / d
    maxd2, amd2 = 0.0, 0
    for i in range(1, d - 1):
        d2 = (y[i + 1] - y[i]) - (y[i] - y[i - 1])
        if d2 < 0.0:
            d2 = -d2
        if d2 > maxd2:
            maxd2 = d2
            amd2 = i
    maxd1 = 0.0
    for i in range(d - 1):
        d1 = y[i + 1] - y[i]
        if d1 < 0.0:
            d1 = -d1
        if d1 > maxd1:
            maxd1 = d1
    sumy2 = 0.0
    for v in y:
        sumy2 += v * v
    sumP, best, second, bidx = 0.0, -1.0, -1.0, 1
    for k in range(1, K + 1):
        re = 0.0
        im = 0.0
        for j in range(d):
            c = CT[(j * K + k - 1) * 2]
            s = CT[(j * K + k - 1) * 2 + 1]
            re += y[j] * c
            im -= y[j] * s
        P = re * re + im * im
        sumP += P
        if P > best:
            second = best
            best = P
            bidx = k
        elif P > second:
            second = P
    ratioTop = best / sumP if sumP > 0.0 else 0.0
    ratioSecond = second / best if best > 0.0 else 0.0
    e = sumy2 - 2.0 * best / d
    if e < 0.0:
        e = 0.0
    rrms = math.sqrt(e / d)
    e2 = sumy2 - 2.0 * (best + second) / d
    if e2 < 0.0:
        e2 = 0.0
    rrms2 = math.sqrt(e2 / d)
    return [mean, sd, halfdiff, maxsplit, rmax, rmin, meanabs, maxabs, float(amax),
            maxd2, float(amd2), maxd1, float(bidx), ratioTop, ratioSecond, rrms, rrms2]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d >= 4 and d % 2 == 0
    K = d // 2 - 1
    ang = 2.0 * math.pi * np.arange(d)[:, None] * np.arange(1, K + 1)[None, :] / d
    CT = np.empty(2 * d * K, dtype=np.float64)
    CT[0::2] = np.cos(ang).ravel()
    CT[1::2] = np.sin(ang).ravel()
    CTl = CT.tolist()
    Xr = records(sys.argv[2])
    yr = records(sys.argv[3])
    Xf = np.array([features(r, d, K, CTl) for r in Xr], dtype=np.float64)
    y = np.array([r[0] for r in yr], dtype=np.int64)
    n = len(y)
    npos = int((y == 1).sum())
    nneg = n - npos
    wpos = nneg / max(npos, 1)
    sw = np.where(y == 1, wpos, 1.0)
    mu = Xf.mean(0)
    s = Xf.std(0)
    s[s < 1e-12] = 1.0
    Z = (Xf - mu) / s
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(1.0 / F)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(1.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            ssum = ww.sum()
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            lg = h @ W2 + b2
            lg = lg - lg.max(axis=1, keepdims=True)
            P = np.exp(lg)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= (ww / ssum)[:, None]
            g2 = h.T @ P + L2 * W2
            gb2 = P.sum(0)
            gh = (P @ W2.T) * (a > 0.0)
            g1 = z.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            grads = [g1, gb1, g2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, d, F, H, C)
    out += CT.astype("<f8").tobytes()
    out += mu.astype("<f8").tobytes() + s.astype("<f8").tobytes()
    out += W1.astype("<f8").tobytes() + b1.astype("<f8").tobytes()
    out += W2.astype("<f8").tobytes() + b2.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* ano-harmonic-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 17 spectral/structural features in C (same fixed op order as train.py; DFT twiddle
 * table read from weights.bin), z-scores them, runs the small ReLU MLP, outputs argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 17
#define MAGIC 0x414E4F31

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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static void compute_features(const unsigned char *b, int d, int K, const double *CT, double *ft) {
    double *y = malloc(sizeof(double) * d);
    double win[8];
    for (int i = 0; i < d; i++) y[i] = b[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += y[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (y[i] - mean) * (y[i] - mean);
    double sd = sqrt(var / d);
    double s1 = 0.0;
    for (int i = 0; i < d / 2; i++) s1 += y[i];
    double s2 = 0.0;
    for (int i = d / 2; i < d; i++) s2 += y[i];
    double halfdiff = s2 / (d - d / 2) - s1 / (d / 2);
    double *pre = malloc(sizeof(double) * (d + 1));
    pre[0] = 0.0;
    for (int i = 0; i < d; i++) pre[i + 1] = pre[i] + y[i];
    double maxsplit = 0.0;
    for (int s = 1; s < d; s++) {
        double dd = (pre[d] - pre[s]) / (d - s) - pre[s] / s;
        if (dd < 0.0) dd = -dd;
        if (dd > maxsplit) maxsplit = dd;
    }
    double rmax = -1e30, rmin = 1e30, sabs = 0.0, maxabs = 0.0;
    int amax = 0;
    for (int i = 0; i < d; i++) {
        int lo = i >= 2 ? i - 2 : 0;
        int hi = i + 3 <= d ? i + 3 : d;
        int L = hi - lo;
        for (int q = 0; q < L; q++) win[q] = y[lo + q];
        qsort(win, L, sizeof(double), cmpd);
        double med = win[L / 2];
        double r = y[i] - med;
        if (r > rmax) rmax = r;
        if (r < rmin) rmin = r;
        double a = r >= 0.0 ? r : -r;
        sabs += a;
        if (a > maxabs) { maxabs = a; amax = i; }
    }
    double meanabs = sabs / d;
    double maxd2 = 0.0;
    int amd2 = 0;
    for (int i = 1; i < d - 1; i++) {
        double d2 = (y[i + 1] - y[i]) - (y[i] - y[i - 1]);
        if (d2 < 0.0) d2 = -d2;
        if (d2 > maxd2) { maxd2 = d2; amd2 = i; }
    }
    double maxd1 = 0.0;
    for (int i = 0; i < d - 1; i++) {
        double d1 = y[i + 1] - y[i];
        if (d1 < 0.0) d1 = -d1;
        if (d1 > maxd1) maxd1 = d1;
    }
    double sumy2 = 0.0;
    for (int i = 0; i < d; i++) sumy2 += y[i] * y[i];
    double sumP = 0.0, best = -1.0, second = -1.0;
    int bidx = 1;
    for (int k = 1; k <= K; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < d; j++) {
            double c = CT[(j * K + k - 1) * 2];
            double s = CT[(j * K + k - 1) * 2 + 1];
            re += y[j] * c;
            im -= y[j] * s;
        }
        double P = re * re + im * im;
        sumP += P;
        if (P > best) { second = best; best = P; bidx = k; }
        else if (P > second) { second = P; }
    }
    double ratioTop = sumP > 0.0 ? best / sumP : 0.0;
    double ratioSecond = best > 0.0 ? second / best : 0.0;
    double e = sumy2 - 2.0 * best / d;
    if (e < 0.0) e = 0.0;
    double rrms = sqrt(e / d);
    double e2 = sumy2 - 2.0 * (best + second) / d;
    if (e2 < 0.0) e2 = 0.0;
    double rrms2 = sqrt(e2 / d);
    ft[0] = mean; ft[1] = sd; ft[2] = halfdiff; ft[3] = maxsplit; ft[4] = rmax; ft[5] = rmin;
    ft[6] = meanabs; ft[7] = maxabs; ft[8] = (double)amax; ft[9] = maxd2; ft[10] = (double)amd2;
    ft[11] = maxd1; ft[12] = (double)bidx; ft[13] = ratioTop; ft[14] = ratioSecond;
    ft[15] = rrms; ft[16] = rrms2;
    free(y); free(pre);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], Fh = hd[2], H = hd[3], C = hd[4];
    if (Fh != F || d < 4 || d % 2 != 0 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long K = d / 2 - 1;
    long expect = 20 + 8L * (2L * d * K + 2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *CT = (const double *)(hd + 5);
    const double *mu = CT + 2L * d * K;
    const double *sdv = mu + F;
    const double *W1 = sdv + F;
    const double *b1 = W1 + (long)F * H;
    const double *W2 = b1 + H;
    const double *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * F);
    double *hact = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    unsigned char ob = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d, (int)K, CT, z);
        for (int j = 0; j < F; j++) z[j] = (z[j] - mu[j]) / sdv[j];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += z[j] * W1[(long)j * H + u];
            hact[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += hact[u] * W2[(long)u * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        ob = best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```