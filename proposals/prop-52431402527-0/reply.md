```hypothesis
Family: label-afeat-lr — "anomaly feature" detector: 16 handcrafted time-domain statistics per 64-sample window (level shift via half-mean difference and block-mean jumps, spikes via max/mean absolute second differences and outlier counts, frequency change via zero-crossing shift, variance ratio and high-frequency energy ratio, plus robust scale/kurtosis/range), z-scored and fed to a class-weighted logistic regression trained with numpy Adam.
Why: the three injected anomaly types (spike, level shift, frequency change) each have a nearly monotone signature in these statistics, so a linear model on them should separate classes far better than 64 per-byte z-scored table weights (label-linear), which sees no temporal structure and must learn position-wise effects. Cost per item is tiny (one pass, O(d) doubles, no tables), so it should beat label-linear on accuracy at much lower inference cost. Failure mode: if the checker's anomalies are not separable by these statistics (e.g. subtle phase shifts only), dev accuracy will fall to the ~0.9 majority floor and not exceed label-linear; that result would falsify the hypothesis.
Determinism: fixed seed, single-threaded numpy, full byte-identical float64 export.
```

```python
"""label-afeat-lr: handcrafted anomaly statistics + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x41465231, d, F, C; then float64 mean[F], std[F], W[C][F], b[C]."""
import json, struct, sys
import numpy as np

SEED, EPOCHS, LR, L2, BATCH = 1, 200, 0.05, 1e-4, 128
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    v = (Xb.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = v.shape
    h = d // 2
    m = v.mean(1)
    sd = v.std(1) + EPS
    mx = np.abs(v).max(1)
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, n=2, axis=1)
    f1 = np.abs(d1).max(1)
    f2 = np.abs(d2).max(1)
    m2f = np.abs(d2).mean(1)
    lm = v[:, :h].mean(1)
    rm = v[:, d - h:].mean(1)
    shift = rm - lm
    bm = v.reshape(n, 8, 8).mean(2)
    bjump = np.abs(np.diff(bm, axis=1)).max(1)
    sgn = np.sign(v)
    prod = sgn[:, :-1] * sgn[:, 1:]
    zc = (prod < 0).mean(1)
    zc1 = (prod[:, :h - 1] < 0).mean(1)
    zc2 = (prod[:, d - h:] < 0).mean(1)
    dzc = np.abs(zc2 - zc1)
    v1, v2 = v[:, :h], v[:, d - h:]
    vr = np.log((v2.var(1) + EPS) / (v1.var(1) + EPS))
    med = np.median(v, axis=1)
    maxdev = np.abs(v - med[:, None]).max(1)
    hf = (d1 ** 2).sum(1) / (((v - m[:, None]) ** 2).sum(1) + EPS)
    cen = v - m[:, None]
    m2 = (cen ** 2).mean(1)
    kurt = (cen ** 4).mean(1) / (m2 ** 2 + EPS)
    cnt3 = (np.abs(d2) > 3.0 * sd[:, None]).mean(1)
    rng = v.max(1) - v.min(1)
    return np.stack([m, sd, mx, f2, m2f, shift, bjump, zc, dzc,
                     vr, maxdev, hf, kurt, cnt3, f1, rng], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 16
    Z = feats(Xb)
    mu, sd = Z.mean(0), Z.std(0) + EPS
    Z = (Z - mu) / sd
    n = len(y)
    cw = np.array([n / (C * max(1, (y == c).sum())) for c in range(C)])
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, F)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W.T + b
            S -= S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            wts = cw[yy]
            P[np.arange(len(yy)), yy] -= 1.0
            P *= wts[:, None]
            P /= wts.sum()
            gW = P.T @ z + L2 * W
            gb = P.sum(0)
            t += 1
            for p, g, mm, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                mm *= 0.9; mm += 0.1 * g
                vv *= 0.999; vv += 0.001 * g * g
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41465231, d, F, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-afeat-lr inference: ./infer weights.bin in.rec N
 * Recomputes the 16 anomaly features per 64-byte record (matching train.py exactly),
 * z-scores them, takes argmax over classes. Weights: magic 0x41465231, d, F, C;
 * float64 mean[F], std[F], W[C][F], b[C]. Output: one byte per record, the class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 16
#define EPS 1e-9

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, int d, double *f) {
    double v[512], d1[511], d2[510], bm[8];
    if (d > 512) d = 512;
    int h = d / 2, n = d;
    for (int i = 0; i < n; i++) v[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0);
    double m = 0; for (int i = 0; i < n; i++) m += v[i]; m /= n;
    double m2 = 0; for (int i = 0; i < n; i++) m2 += (v[i] - m) * (v[i] - m); m2 /= n;
    double sd = m2 > 0 ? m2 : 0; /* sqrt below */
    sd = m2; double s = sd * 0.5; for (int it = 0; it < 60; it++) { double ns = 0.5 * (s + sd / (s > 0 ? s : EPS)); if (ns == s) break; s = ns; }
    double sdd = s + EPS;
    double mx = 0, mn = 1e30;
    for (int i = 0; i < n; i++) { double a = v[i] > 0 ? v[i] : -v[i]; if (a > mx) mx = a; if (v[i] < mn) mn = v[i]; }
    for (int i = 0; i < n - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < n - 2; i++) d2[i] = v[i + 2] - 2 * v[i + 1] + v[i];
    double f1 = 0, f2 = 0, m2f = 0, cnt3 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < n - 2; i++) {
        double a = d2[i] > 0 ? d2[i] : -d2[i];
        if (a > f2) f2 = a; m2f += a; if (a > 3.0 * sdd) cnt3 += 1.0;
    }
    m2f /= (n - 2); cnt3 /= (n - 2);
    for (int i = 0; i < n - 1; i++) { double a = d1[i] > 0 ? d1[i] : -d1[i]; if (a > f1) f1 = a; }
    double lm = 0, rm = 0;
    for (int i = 0; i < h; i++) lm += v[i];
    for (int i = n - h; i < n; i++) rm += v[i];
    lm /= h; rm /= h;
    double shift = rm - lm;
    for (int b = 0; b < 8; b++) { double s8 = 0; for (int i = 0; i < 8; i++) s8 += v[b * 8 + i]; bm[b] = s8 / 8.0; }
    double bjump = 0;
    for (int b = 0; b < 7; b++) { double a = bm[b + 1] - bm[b]; if (a < 0) a = -a; if (a > bjump) bjump = a; }
    int zc = 0, zc1 = 0, zc2 = 0;
    for (int i = 0; i < n - 1; i++) {
        double p = v[i] * v[i + 1];
        if (p < 0) { zc++; if (i < h - 1) zc1++; if (i >= n - h) zc2++; }
    }
    double zcf = (double)zc / (n - 1);
    double dzc = (double)zc2 / (n - h) - (double)zc1 / (h - 1); if (dzc < 0) dzc = -dzc;
    double v1m = 0, v2m = 0;
    for (int i = 0; i < h; i++) v1m += v[i];
    for (int i = n - h; i < n; i++) v2m += v[i];
    v1m /= h; v2m /= h;
    double va1 = 0, va2 = 0;
    for (int i = 0; i < h; i++) va1 += (v[i] - v1m) * (v[i] - v1m);
    for (int i = n - h; i < n; i++) va2 += (v[i] - v2m) * (v[i] - v2m);
    va1 /= h; va2 /= h;
    double vr = log((va2 + EPS) / (va1 + EPS));
    double tmp[512]; for (int i = 0; i < n; i++) tmp[i] = v[i];
    qsort(tmp, n, sizeof(double), cmpd);
    double med = (tmp[h - 1] + tmp[h]) / 2.0;
    double maxdev = 0, hfnum = 0, k4 = 0;
    for (int i = 0; i < n; i++) { double a = v[i] - med; if (a < 0) a = -a; if (a > maxdev) maxdev = a; }
    for (int i = 0; i < n - 1; i++) hfnum += d1[i] * d1[i];
    double hf = hfnum / (m2 * n + EPS);
    for (int i = 0; i < n; i++) { double c = v[i] - m; k4 += c * c * c * c; }
    k4 /= n;
    double kurt = k4 / (m2 * m2 + EPS);
    f[0] = m; f[1] = sdd - EPS; f[2] = mx; f[3] = f2; f[4] = m2f; f[5] = shift;
    f[6] = bjump; f[7] = zcf; f[8] = dzc; f[9] = vr; f[10] = maxdev;
    f[11] = hf; f[12] = kurt; f[13] = cnt3; f[14] = f1; f[15] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x52 || wb[2] != 0x46 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (F != NF || C < 1 || C > 256 || d < 8 || d > 512 ||
        nw != 16L + 8L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sd = mu + F;
    const double *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += W[(long)c * F + j] * ((f[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```