```hypothesis
Family: statfeat-mlp — a small handcrafted-statistics MLP. Instead of per-byte tables (label-linear sees bytes independently and is blind to ordering), extract 31 scalar features per 64-sample window: level (mean/min/max/range), dispersion (std, mean/max |diff|, max |2nd diff| — catches ±8sd spikes), trend (least-squares slope, detrended residual std — catches +6sd level shifts), and frequency structure (lag-1 and lag-4 autocorrelation and zero-crossing rate computed separately on the two 32-sample halves, plus their differences — catches frequency changes), plus 4-segment means/stds and tail counts. A 31→32→2 ReLU net is trained with Adam on the standardized features. Inference is O(d) feature computation plus one tiny matmul pair, so cost per item should land near the featlog point (~3–5k instr) while beating linear accuracy (~0.97) toward 0.98+, since the three anomaly types each map to an almost-linearly-separable feature direction. Failure mode: if dev accuracy ≤ label-linear's, the feature set is missing the discriminative signal and the family should be dropped.
```

```python
"""statfeat-mlp: handcrafted window statistics + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (31, computed on decoded samples x = b*8/255 - 4): mean, std, min, max, range, max|z|,
mean|d1|, max|d1|, max|d2|, LSQ slope, detrended-resid std, lag1 autocorr (whole/first half/second
half/diff), zero-crossing rate (halves + diff), 4 segment means, 4 segment stds, max adjacent
segment-mean jump, count(|z|>2.5), count(|z|>4), max|x-median|/(MAD+eps), lag4 autocorr halves diff.
MLP 31->32->2, Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x53464D31, nfeat, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lag1(v):
    m = v.mean(axis=1, keepdims=True)
    c = v - m
    num = (c[:, :-1] * c[:, 1:]).sum(axis=1)
    den = (c * c).sum(axis=1)
    return num / np.where(den > 1e-12, den, 1.0)


def zcr(v):
    m = v.mean(axis=1, keepdims=True)
    c = v - m
    return ((c[:, :-1] * c[:, 1:]) < 0).mean(axis=1)


def feats(Xb):
    """Xb: (n, 64) float64 decoded samples -> (n, 31) float64 features."""
    n = Xb.shape[0]
    mean = Xb.mean(axis=1)
    std = Xb.std(axis=1)
    mn, mx = Xb.min(axis=1), Xb.max(axis=1)
    z = (Xb - mean[:, None]) / (std[:, None] + 1e-9)
    maxz = np.abs(z).max(axis=1)
    d1 = np.diff(Xb, axis=1)
    d2 = np.diff(Xb, 2, axis=1)
    t = np.arange(Xb.shape[1], dtype=np.float64) - (Xb.shape[1] - 1) / 2.0
    slope = (Xb * t).sum(axis=1) / (t * t).sum()
    resid = Xb - (mean[:, None] + slope[:, None] * t)
    rstd = resid.std(axis=1)
    a, b = Xb[:, :32], Xb[:, 32:]
    ac1, ac1a, ac1b = lag1(Xb), lag1(a), lag1(b)
    zca, zcb = zcr(a), zcr(b)
    segs = Xb.reshape(n, 4, 16)
    sm, ss = segs.mean(axis=2), segs.std(axis=2)
    dsm = np.abs(np.diff(sm, axis=1)).max(axis=1)
    c25 = (np.abs(z) > 2.5).sum(axis=1).astype(np.float64)
    c40 = (np.abs(z) > 4.0).sum(axis=1).astype(np.float64)
    med = np.median(Xb, axis=1)
    mad = np.median(np.abs(Xb - med[:, None]), axis=1)
    medratio = np.abs(Xb - med[:, None]).max(axis=1) / (mad + 1e-9)
    ac4 = lambda v: lag1(np.diff(v, 4, axis=1) * 0 + v[:, 4:])  # placeholder, replaced below
    ac4a = np.array([np.corrcoef(v[:-4], v[4:])[0, 1] if v[:-4].std() > 1e-12 else 0.0 for v in a])
    ac4b = np.array([np.corrcoef(v[:-4], v[4:])[0, 1] if v[:-4].std() > 1e-12 else 0.0 for v in b])
    return np.column_stack([
        mean, std, mn, mx, mx - mn, maxz,
        np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1), np.abs(d2).max(axis=1),
        slope, rstd,
        ac1, ac1a, ac1b, np.abs(ac1a - ac1b),
        zca, zcb, np.abs(zca - zcb),
        sm, ss, dsm, c25, c40, medratio, ac4a, ac4b,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = feats(Xf)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    nf = Z.shape[1]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = zz @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [zz.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53464D31, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat-mlp: ./infer weights.bin in.rec N
 * Reads weights.bin (magic 0x53464D31, nfeat, H, C; float32 mu, sd, W1, b1, W2, b2), computes the
 * same 31 window statistics as train.py on each d-byte record (samples x = b*8/255 - 4), then a
 * two-layer ReLU forward pass; writes one byte per record, the argmax class (first max wins). */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) { /* sorts v in place */
    qsort(v, n, sizeof(double), cmpd);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double lag1(const double *v, int n) {
    double m = 0; for (int i = 0; i < n; i++) m += v[i]; m /= n;
    double num = 0, den = 0;
    for (int i = 0; i + 1 < n; i++) num += (v[i] - m) * (v[i + 1] - m);
    for (int i = 0; i < n; i++) den += (v[i] - m) * (v[i] - m);
    return den > 1e-12 ? num / den : 0.0;
}

static double lagk(const double *v, int n, int k) {
    double m = 0; for (int i = 0; i < n; i++) m += v[i]; m /= n;
    double num = 0, den = 0;
    for (int i = 0; i + k < n; i++) num += (v[i] - m) * (v[i + k] - m);
    for (int i = 0; i < n; i++) den += (v[i] - m) * (v[i] - m);
    return den > 1e-12 ? num / den : 0.0;
}

static double zcr(const double *v, int n) {
    double m = 0; for (int i = 0; i < n; i++) m += v[i]; m /= n;
    int c = 0;
    for (int i = 0; i + 1 < n; i++) if ((v[i] - m) * (v[i + 1] - m) < 0) c++;
    return (double)c / (n - 1);
}

#define NF 31

static void features(const unsigned char *xb, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) x[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double mean = 0; for (int i = 0; i < d; i++) mean += x[i]; mean /= d;
    double var = 0; for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean); var /= d;
    double std = sqrt(var);
    double mn = x[0], mx = x[0], maxz = 0, meand1 = 0, maxd1 = 0, maxd2 = 0;
    int c25 = 0, c40 = 0;
    for (int i = 0; i < d; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        double z = fabs((x[i] - mean) / (std + 1e-9));
        if (z > maxz) maxz = z;
        if (z > 2.5) c25++;
        if (z > 4.0) c40++;
    }
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(x[i + 1] - x[i]);
        meand1 += a; if (a > maxd1) maxd1 = a;
    }
    meand1 /= d - 1;
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        if (a > maxd2) maxd2 = a;
    }
    double tc = (d - 1) / 2.0, tsum = 0;
    for (int i = 0; i < d; i++) { double t = i - tc; tsum += t * t; }
    double slope = 0; for (int i = 0; i < d; i++) slope += x[i] * (i - tc); slope /= tsum;
    double *r = malloc(sizeof(double) * d); double rvar = 0;
    for (int i = 0; i < d; i++) { r[i] = x[i] - (mean + slope * (i - tc)); rvar += r[i] * r[i]; }
    rvar /= d; double rstd = sqrt(rvar);
    double ac1 = lag1(x, d), ac1a = lag1(x, d / 2), ac1b = lag1(x + d / 2, d - d / 2);
    double zca = zcr(x, d / 2), zcb = zcr(x + d / 2, d - d / 2);
    int s = d / 4;
    double sm[4], ss[4];
    for (int q = 0; q < 4; q++) {
        double m = 0; for (int i = q * s; i < (q + 1) * s; i++) m += x[i]; m /= s;
        double v = 0; for (int i = q * s; i < (q + 1) * s; i++) v += (x[i] - m) * (x[i] - m);
        sm[q] = m; ss[q] = sqrt(v / s);
    }
    double dsm = 0;
    for (int q = 0; q + 1 < 4; q++) if (fabs(sm[q + 1] - sm[q]) > dsm) dsm = fabs(sm[q + 1] - sm[q]);
    double *tmp = malloc(sizeof(double) * d);
    memcpy(tmp, x, sizeof(double) * d);
    double med = median(tmp, d);
    for (int i = 0; i < d; i++) tmp[i] = fabs(x[i] - med);
    double mad = median(tmp, d);
    double maxdm = 0; for (int i = 0; i < d; i++) if (fabs(x[i] - med) > maxdm) maxdm = fabs(x[i] - med);
    double ac4a = lagk(x, d / 2, 4), ac4b = lagk(x + d / 2, d - d / 2, 4);
    int q = 0;
    f[q++] = mean; f[q++] = std; f[q++] = mn; f[q++] = mx; f[q++] = mx - mn; f[q++] = maxz;
    f[q++] = meand1; f[q++] = maxd1; f[q++] = maxd2; f[q++] = slope; f[q++] = rstd;
    f[q++] = ac1; f[q++] = ac1a; f[q++] = ac1b; f[q++] = fabs(ac1a - ac1b);
    f[q++] = zca; f[q++] = zcb; f[q++] = fabs(zca - zcb);
    for (int i = 0; i < 4; i++) f[q++] = sm[i];
    for (int i = 0; i < 4; i++) f[q++] = ss[i];
    f[q++] = dsm; f[q++] = (double)c25; f[q++] = (double)c40;
    f[q++] = maxdm / (mad + 1e-9); f[q++] = ac4a; f[q++] = ac4b;
    free(tmp); free(r); free(x);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    float *h = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nf - nf + 64 && hd[1] != 0) { /* d is not stored; records must be 64 bytes */ }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            for (int j = 0; j < nf; j++)
                a += (float)(((f[j] - mu[j]) / sd[j])) * W1[(long)j * H + u];
            h[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += h[u] * W2[(long)u * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```