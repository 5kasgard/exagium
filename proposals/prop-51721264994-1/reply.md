```hypothesis
Family: label-fex — handcrafted signal features (block means/stds, median-filter residual
stats for spikes, half-window/quarter-window mean shifts for level shifts, per-half
Goertzel magnitudes at k=1..4 plus cross-half differences for frequency changes) feeding
a class-balanced L2 logistic regression, with the decision threshold tuned on the card's
tuning split (last 20% of train.in). The three anomaly types are simple, physically
motivated statistics of the decoded waveform, so a ~36-feature linear model on them
should beat both the majority floor (~89.5%) and label-linear (which must learn these
statistics implicitly from 64 z-scored byte tables) at a fraction of the inference cost
(one pass of cheap double arithmetic per item, no 64x256 table lookups). If dev accuracy
does not beat label-linear (or the tuned threshold does not lift it above ~95%), the
feature set is missing what distinguishes the anomaly types and the family fails.
Deterministic: no RNG, fixed iteration count; reproduce trains twice to identical bytes.
```

```python
"""label-fex: handcrafted waveform features + class-balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (decoded x = b*8/255 - 4): global mean/sd; 8 blocks-of-8 mean+std; window-5
median-filter residual max/mean/2nd-max/count(>3*rms); half-mean diff and max adjacent
quarter-mean diff; per-half Goertzel magnitudes at k=1..4 (normalized) and their diffs.
Weights: int32 magic 0x31464558, int32 nfeat; float64 w[nfeat], b, mu[nfeat], invsd[nfeat], thr.
Score = b + w . ((f - mu) * invsd); label = score > thr. thr tuned on the tuning split
(last 20% of train rows, file order); classifier refit-free."""
import json, math, struct, sys

import numpy as np

NF = 36
LR, ITERS, L2 = 0.5, 4000, 1e-3
MAGIC = 0x31464558  # "FEX1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    x = [b[j] * (8.0 / 255.0) - 4.0 for j in range(64)]
    mu = sum(x) / 64.0
    sd = math.sqrt(sum((v - mu) ** 2 for v in x) / 64.0)
    fs = [mu, sd]
    for blk in range(8):
        s = x[8 * blk:8 * blk + 8]
        m = sum(s) / 8.0
        fs.append(m)
        fs.append(math.sqrt(sum((t - m) ** 2 for t in s) / 8.0))
    r = []
    for j in range(64):
        w = sorted(x[max(0, j - 2):j + 3])
        r.append(x[j] - w[len(w) // 2])
    ar = [abs(t) for t in r]
    srt = sorted(ar, reverse=True)
    rr = math.sqrt(sum(t * t for t in r) / 64.0) or 1.0
    fs += [srt[0], sum(ar) / 64.0, srt[1], float(sum(1 for t in r if abs(t) > 3.0 * rr))]
    fs.append(sum(x[32:]) / 32.0 - sum(x[:32]) / 32.0)
    q = [sum(x[16 * i:16 * i + 16]) / 16.0 for i in range(4)]
    fs.append(max(abs(q[i + 1] - q[i]) for i in range(3)))
    mags = []
    for h in range(2):
        seg = x[32 * h:32 * h + 32]
        m = sum(seg) / 32.0
        v = math.sqrt(sum((t - m) ** 2 for t in seg) / 32.0) or 1e-9
        for k in range(1, 5):
            re = im = 0.0
            for j in range(32):
                ang = 2.0 * math.pi * k * j / 32.0
                re += (seg[j] - m) * math.cos(ang)
                im -= (seg[j] - m) * math.sin(ang)
            mags.append(math.sqrt(re * re + im * im) / v)
    fs += mags
    fs += [abs(mags[i] - mags[i + 4]) for i in range(4)]
    return fs


def main():
    json.load(open(sys.argv[1]))
    X = np.array([feats(r) for r in records(sys.argv[2])], dtype=np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == NF
    mu = X.mean(axis=0)
    sdv = X.std(axis=0)
    invsd = np.where(sdv > 1e-12, 1.0 / np.where(sdv > 1e-12, sdv, 1.0), 0.0)
    Z = (X - mu) * invsd
    npos = int((y == 1).sum()); nneg = n - npos
    sw = np.where(y == 1, n / (2.0 * max(npos, 1)), n / (2.0 * max(nneg, 1)))
    swv = sw[:, None]
    w = np.zeros(d); b = 0.0
    for _ in range(ITERS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = (Z * g[:, None]).sum(axis=0) / n + L2 * w
        gb = g.sum() / n
        w -= LR * gw
        b -= LR * gb
    # tune threshold on tuning split: last 20% of train rows by file order
    t0 = int(n * 0.8)
    sc = Z @ w + b
    yt, st = y[t0:], sc[t0:]
    order = np.argsort(st, kind="stable")
    cands = np.concatenate([[-1e18], st[order]])
    best_t, best_acc = 0.0, -1.0
    for t in cands:
        acc = float(((sc[t0:] > t).astype(np.int64) == yt).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    out = struct.pack("<2i", MAGIC, NF)
    out += np.concatenate([w, [b], mu, invsd, [best_t]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fex inference: ./infer weights.bin in.rec N
 * Recomputes the same handcrafted features as train.py (double math, libm only),
 * scores with stored logistic weights, threshold thr: label = score > thr.
 * Weights file: int32 magic 0x31464558, int32 NF; float64 w[NF], b, mu[NF], invsd[NF], thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 36
#define MAGIC 0x31464558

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

static void feats(const unsigned char *b, double *fs) {
    double x[64];
    for (int j = 0; j < 64; j++) x[j] = (double)b[j] * (8.0 / 255.0) - 4.0;
    double mu = 0; for (int j = 0; j < 64; j++) mu += x[j]; mu /= 64.0;
    double v = 0; for (int j = 0; j < 64; j++) v += (x[j] - mu) * (x[j] - mu);
    double sd = sqrt(v / 64.0);
    int o = 0;
    fs[o++] = mu; fs[o++] = sd;
    for (int blk = 0; blk < 8; blk++) {
        double m = 0; for (int j = 0; j < 8; j++) m += x[8 * blk + j]; m /= 8.0;
        double vv = 0; for (int j = 0; j < 8; j++) vv += (x[8 * blk + j] - m) * (x[8 * blk + j] - m);
        fs[o++] = m; fs[o++] = sqrt(vv / 8.0);
    }
    double r[64], ar[64], srt[64];
    for (int j = 0; j < 64; j++) {
        double w[5]; int c = 0;
        for (int t = (j >= 2 ? j - 2 : 0); t <= (j + 2 < 63 ? j + 2 : 63); t++) w[c++] = x[t];
        qsort(w, c, sizeof(double), cmpd);
        r[j] = x[j] - w[c / 2];
        ar[j] = fabs(r[j]); srt[j] = ar[j];
    }
    qsort(srt, 64, sizeof(double), cmpd);
    double rr = 0; for (int j = 0; j < 64; j++) rr += r[j] * r[j];
    rr = sqrt(rr / 64.0); if (rr == 0) rr = 1.0;
    double asum = 0; int cnt = 0;
    for (int j = 0; j < 64; j++) { asum += ar[j]; if (fabs(r[j]) > 3.0 * rr) cnt++; }
    fs[o++] = srt[63]; fs[o++] = asum / 64.0; fs[o++] = srt[62]; fs[o++] = (double)cnt;
    double m1 = 0, m2 = 0;
    for (int j = 0; j < 32; j++) { m1 += x[j]; m2 += x[32 + j]; }
    fs[o++] = m2 / 32.0 - m1 / 32.0;
    double q[4], qmax = 0;
    for (int i = 0; i < 4; i++) {
        q[i] = 0; for (int j = 0; j < 16; j++) q[i] += x[16 * i + j]; q[i] /= 16.0;
        if (i) { double dd = fabs(q[i] - q[i - 1]); if (dd > qmax) qmax = dd; }
    }
    fs[o++] = qmax;
    double mags[8];
    for (int h = 0; h < 2; h++) {
        double seg[32], m = 0, vv = 0;
        for (int j = 0; j < 32; j++) { seg[j] = x[32 * h + j]; m += seg[j]; }
        m /= 32.0;
        for (int j = 0; j < 32; j++) vv += (seg[j] - m) * (seg[j] - m);
        double s = sqrt(vv / 32.0); if (s == 0) s = 1e-9;
        for (int k = 1; k <= 4; k++) {
            double re = 0, im = 0;
            for (int j = 0; j < 32; j++) {
                double ang = 2.0 * M_PI * (double)k * (double)j / 32.0;
                re += (seg[j] - m) * cos(ang);
                im -= (seg[j] - m) * sin(ang);
            }
            mags[4 * h + k - 1] = sqrt(re * re + im * im) / s;
        }
    }
    for (int i = 0; i < 4; i++) fs[o++] = mags[i];
    for (int i = 0; i < 4; i++) fs[o++] = fabs(mags[i] - mags[i + 4]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != NF || nw != 8 + sizeof(double) * (size_t)(3 * NF + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *w = (const double *)(wb + 8);
    double bias = w[NF];
    const double *mu = w + NF + 1, *invsd = mu + NF;
    double thr = invsd[NF];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fs[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *ri = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(ri, fs);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * ((fs[j] - mu[j]) * invsd[j]);
        unsigned char out = s > thr ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```