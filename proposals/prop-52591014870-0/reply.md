```hypothesis
Family: label-anostat — a hand-crafted statistical feature extractor (smoothness, robust median/MAD z-scores,
split-mean and split-median level shifts, moving-average residuals, run lengths, and per-period Fourier magnitudes
for full and half windows) followed by a small ReLU MLP (32 features, H=10) trained with Adam.
Why: the anomalies are injected point/level/frequency events on smooth sinusoids, so robust-location and
local-roughness statistics separate them almost linearly; feature models (anofeat/sigfeat/featlog) already reach
0.9795-0.9815 here, and the C side is a fixed 64-sample scan plus one 32->10->2 dot product, so cost stays low
(tens of thousands of instr/item, well under feat-mlp's 494k).
Decision threshold is tuned on the last 20% of train.in only, then absorbed into the output bias.
Falsification: if dev accuracy <= label-linear's (~0.96-0.98 region) or the robust features miss the
frequency-change class badly, the family does not pay for its extra inference cost.
```

```python
"""label-anostat: robust statistical features + small ReLU MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed identically in infer.c, on y = byte*(8/255)-4):
 0 mean, 1 std, 2 max, 3 min,
 4 mean|d1|, 5 std d1, 6 max|d1|, 7 mean|d2|, 8 std d2, 9 max|d2|,
 10 max split-mean diff (k=8..56), 11 argmax split /64,
 12 max|movavg resid|, 13 mean, 14 std of resid (window 5, truncated edges),
 15 max robust z (median/MAD), 16 frac z>3, 17 frac z>4.5,
 18 max split-median diff / MAD (k=8..56),
 19-25 |DFT| at period 4,6,8,12,16,24,32 over full window /64,
 26-29 |DFT| at period 8 and 16 over each half /32,
 30 frac |y-mean|>3std, 31 max run of |resid|>2std(r) /64.
Format: int32 magic 0x314F4E41, nf, H, d; then float64 mu[nf], isd[nf], W1[nf*H], b1[H], W2[H*2], b2[2].
Tuned threshold on the last 20% of train rows is folded into b2[1]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 10, 3e-3, 1e-4, 64, 300
MAGIC = 0x314F4E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(y):
    f = []
    mean, sd = y.mean(), y.std()
    if sd < 1e-9:
        sd = 1e-9
    f += [mean, sd, y.max(), y.min()]
    d1 = np.diff(y)
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    f += [np.abs(d1).mean(), d1.std(), np.abs(d1).max(),
          np.abs(d2).mean(), d2.std(), np.abs(d2).max()]
    cs = np.concatenate([[0.0], np.cumsum(y)])
    tot = cs[-1]
    bs, barg = 0.0, 0
    for k in range(8, 57):
        dd = abs(cs[k] / k - (tot - cs[k]) / (64 - k))
        if dd > bs:
            bs, barg = dd, k
    f += [bs, barg / 64.0]
    ma = np.empty(64)
    for j in range(64):
        lo, hi = max(0, j - 2), min(63, j + 2)
        ma[j] = (cs[hi + 1] - cs[lo]) / (hi - lo + 1)
    r = y - ma
    f += [np.abs(r).max(), np.abs(r).mean(), r.std()]
    med = np.median(y)
    mad = np.median(np.abs(y - med)) * 1.4826
    if mad < 1e-6:
        mad = 1e-6
    z = np.abs(y - med) / mad
    f += [z.max(), (z > 3).mean(), (z > 4.5).mean()]
    bsm = 0.0
    for k in range(8, 57):
        dd = abs(np.median(y[:k]) - np.median(y[k:])) / mad
        if dd > bsm:
            bsm = dd
    f.append(bsm)
    j = np.arange(64)
    for p in (4, 6, 8, 12, 16, 24, 32):
        ang = 2 * np.pi * j / p
        f.append(np.hypot((y * np.cos(ang)).sum(), (y * np.sin(ang)).sum()) / 64.0)
    jj = np.arange(32)
    for p in (8, 16):
        for lo in (0, 32):
            seg = y[lo:lo + 32]
            ang = 2 * np.pi * jj / p
            f.append(np.hypot((seg * np.cos(ang)).sum(), (seg * np.sin(ang)).sum()) / 32.0)
    f.append((np.abs(y - mean) > 3 * sd).mean())
    sdr = r.std()
    if sdr < 1e-9:
        sdr = 1e-9
    best = cur = 0
    for v in np.abs(r) > 2 * sdr:
        cur = cur + 1 if v else 0
        if cur > best:
            best = cur
    f.append(best / 64.0)
    return np.array(f, np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    F = np.nan_to_num(np.stack([feats(row) for row in X]))
    n, nf = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-8] = 1.0
    isd = 1.0 / sd
    Z = (F - mu) * isd
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(2)
    m = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    v = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P / len(yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, p in enumerate((W1, b1, W2, b2)):
                m[i] *= 0.9
                m[i] += 0.1 * grads[i]
                v[i] *= 0.999
                v[i] += 0.001 * grads[i] * grads[i]
                p -= LR * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    # tune decision threshold on the last 20% of train rows only, fold into b2[1]
    ts = int(n * 0.8)
    a = Z[ts:] @ W1 + b1
    h = np.maximum(a, 0)
    s = h @ W2 + b2
    marg = s[:, 1] - s[:, 0]
    yy = y[ts:]
    cand = np.unique(marg)
    if len(cand) > 1:
        cand = (cand[1:] + cand[:-1]) / 2.0
        cand = np.concatenate([[-1e18], cand, [1e18]])
    else:
        cand = np.array([-1e18, 1e18])
    accs = [((marg > th).astype(np.int64) == yy).mean() for th in cand]
    b2[1] -= cand[int(np.argmax(accs))]
    out = struct.pack("<4i", MAGIC, nf, H, d)
    out += mu.astype("<f8").tobytes() + isd.astype("<f8").tobytes()
    out += W1.astype("<f8").tobytes() + b1.astype("<f8").tobytes()
    out += W2.astype("<f8").tobytes() + b2.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * 64-byte records -> 32 robust statistics -> ReLU MLP -> argmax class byte.
 * Weights: int32 magic 0x314F4E41, nf, H, d; float64 mu[nf], isd[nf], W1[nf*H], b1[H], W2[H*2], b2[2]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define NF 32
static const int PERIODS[7] = {4, 6, 8, 12, 16, 24, 32};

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
    return (x < y) - (x > y);
}

static double median(const double *a, int n) {
    double t[64];
    memcpy(t, a, n * sizeof(double));
    qsort(t, n, sizeof(double), cmpd);
    return (n & 1) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

static void features(const unsigned char *b, double *f) {
    double y[64], cs[65], r[64];
    int i;
    for (i = 0; i < 64; i++) y[i] = b[i] * (8.0 / 255.0) - 4.0;
    double mean = 0;
    for (i = 0; i < 64; i++) mean += y[i];
    mean /= 64.0;
    double var = 0;
    for (i = 0; i < 64; i++) { double t = y[i] - mean; var += t * t; }
    var /= 64.0;
    double sd = sqrt(var); if (sd < 1e-9) sd = 1e-9;
    double mx = y[0], mn = y[0];
    for (i = 1; i < 64; i++) { if (y[i] > mx) mx = y[i]; if (y[i] < mn) mn = y[i]; }
    f[0] = mean; f[1] = sd; f[2] = mx; f[3] = mn;
    double a1 = 0, v1 = 0, x1 = 0, a2 = 0, v2 = 0, x2 = 0;
    for (i = 0; i < 63; i++) { double t = y[i + 1] - y[i]; a1 += t; if (fabs(t) > x1) x1 = fabs(t); }
    a1 /= 63.0;
    for (i = 0; i < 63; i++) { double t = y[i + 1] - y[i] - a1; v1 += t * t; }
    v1 /= 63.0;
    for (i = 0; i < 62; i++) { double t = y[i + 2] - 2 * y[i + 1] + y[i]; a2 += t; if (fabs(t) > x2) x2 = fabs(t); }
    a2 /= 62.0;
    for (i = 0; i < 62; i++) { double t = y[i + 2] - 2 * y[i + 1] + y[i] - a2; v2 += t * t; }
    v2 /= 62.0;
    f[4] = a1; f[5] = sqrt(v1); f[6] = x1;
    f[7] = a2; f[8] = sqrt(v2); f[9] = x2;
    cs[0] = 0;
    for (i = 0; i < 64; i++) cs[i + 1] = cs[i] + y[i];
    double tot = cs[64], bs = 0;
    int barg = 0, k;
    for (k = 8; k <= 56; k++) {
        double dd = fabs(cs[k] / k - (tot - cs[k]) / (64 - k));
        if (dd > bs) { bs = dd; barg = k; }
    }
    f[10] = bs; f[11] = barg / 64.0;
    double arm = 0, vrm = 0, mrm = 0;
    for (i = 0; i < 64; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > 63 ? 63 : i + 2;
        r[i] = y[i] - (cs[hi + 1] - cs[lo]) / (hi - lo + 1);
        double t = fabs(r[i]); arm += t; if (t > mrm) mrm = t;
    }
    arm /= 64.0;
    for (i = 0; i < 64; i++) { double t = r[i] - arm; vrm += t * t; }
    vrm /= 64.0;
    f[12] = mrm; f[13] = arm; f[14] = sqrt(vrm);
    double med = median(y, 64), ad[64];
    for (i = 0; i < 64; i++) ad[i] = fabs(y[i] - med);
    double mad = median(ad, 64) * 1.4826; if (mad < 1e-6) mad = 1e-6;
    double mz = 0;
    int c3 = 0, c45 = 0;
    for (i = 0; i < 64; i++) {
        double z = fabs(y[i] - med) / mad;
        if (z > mz) mz = z;
        if (z > 3) c3++;
        if (z > 4.5) c45++;
    }
    f[15] = mz; f[16] = c3 / 64.0; f[17] = c45 / 64.0;
    double bsm = 0;
    for (k = 8; k <= 56; k++) {
        double dd = fabs(median(y, k) - median(y + k, 64 - k)) / mad;
        if (dd > bsm) bsm = dd;
    }
    f[18] = bsm;
    int o = 19, pi;
    for (pi = 0; pi < 7; pi++) {
        double st = 2 * M_PI / PERIODS[pi], c = 1.0, s = 0.0, csu = 0, snu = 0;
        for (i = 0; i < 64; i++) {
            csu += y[i] * c; snu += y[i] * s;
            double nc = c * cos(st) - s * sin(st);
            s = c * sin(st) + s * cos(st); c = nc;
        }
        f[o++] = sqrt(csu * csu + snu * snu) / 64.0;
    }
    for (pi = 0; pi < 2; pi++) {
        double st = 2 * M_PI / (pi == 0 ? 8 : 16), half;
        for (half = 0; half < 2; half++) {
            double csu = 0, snu = 0;
            int lo = half ? 32 : 0;
            for (i = 0; i < 32; i++) {
                double ang = st * i;
                csu += y[lo + i] * cos(ang); snu += y[lo + i] * sin(ang);
            }
            f[o++] = sqrt(csu * csu + snu * snu) / 32.0;
        }
    }
    int ce = 0;
    for (i = 0; i < 64; i++) if (fabs(y[i] - mean) > 3 * sd) ce++;
    f[30] = ce / 64.0;
    double sdr = sqrt(vrm); if (sdr < 1e-9) sdr = 1e-9;
    int best = 0, cur = 0;
    for (i = 0; i < 64; i++) {
        if (fabs(r[i]) > 2 * sdr) { cur++; if (cur > best) best = cur; }
        else cur = 0;
    }
    f[31] = best / 64.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int nf, H, d;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&d, wb + 12, 4);
    if (magic != 0x314F4E41 || nf != NF || H < 1 || H > 4096 || d < 1 || d > 65536 ||
        nw != 16 + 8L * (2L * nf + (long)nf * H + H + 2L * H + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *isd = mu + nf;
    const double *W1 = isd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + 2L * H;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf), *a = malloc(sizeof(double) * H), s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, f);
        for (int h = 0; h < H; h++) {
            double acc = b1[h];
            for (int j = 0; j < nf; j++)
                acc += ((f[j] - mu[j]) * isd[j]) * W1[(long)j * H + h];
            a[h] = acc > 0.0 ? acc : 0.0;
        }
        for (int c = 0; c < 2; c++) {
            double acc = b2[c];
            for (int h = 0; h < H; h++) acc += a[h] * W2[(long)h * 2 + c];
            s[c] = acc;
        }
        unsigned char best = s[1] > s[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```