```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature detector with a logistic head. Instead of
learning per-byte tables from raw bytes, train.py extracts 10 interpretable per-window features
(max second difference, max |x-mean|, max split-point mean shift, log quarter high-pass energy
ratio, half-window zero-crossing difference, sd, mean, and squares of the first three), then fits
deterministic L2 logistic regression (Adam, zero init, no RNG) on the standardized features; the
decision threshold is tuned on the card's tuning split (last 20% of train.in) and baked into the
bias. The card says anomalies are injected spikes (+8 sd), level shifts (+6 sd) and frequency
changes; features 0-2 catch spikes and shifts almost deterministically, features 3-4 catch
spectral changes, so accuracy should clearly beat the 89.5% majority floor and the per-byte
linear table, at ~10x lower per-item cost (O(d) arithmetic, no 256-entry table lookups).
Failure mode: if the frequency-change anomaly type is not caught by the spectral features, gains
shrink to the spike/shift share; if dev accuracy <= label-linear, the hypothesis is refuted.
Feature computation is duplicated verbatim (same double-order arithmetic) in train.py and
infer.c so weights transfer exactly; -ffp-contract=off keeps C deterministic.
```

```python
"""label-anofeat: hand-crafted anomaly features + L2 logistic regression for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (double, x[i] = b[i]*(8.0/255.0)-4.0, computed left-to-right exactly as in infer.c):
 0 max |x[t]-(x[t-1]+x[t+1])*0.5|, 1 max |x[t]-mean|, 2 max split-point mean shift (s=8..56),
 3 log((max+1e-9)/(min+1e-9)) of 4 quarter high-pass energies, 4 |zero-crossings second half -
 first half| of (x-mean), 5 sd, 6 mean, 7-9 squares of 0,1,2.
Weights: int32 magic 0x31464541, int32 NF; double w[NF]; double bias (threshold tuned on the
card's tuning split, last 20% of train rows in file order, baked into the bias)."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31464541
NF = 10
ITERS, LR, L2 = 3000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    """Exactly mirrors infer.c: same operations, same order, IEEE doubles."""
    x = [b[i] * (8.0 / 255.0) - 4.0 for i in range(64)]
    s = 0.0
    for i in range(64):
        s += x[i]
    mean = s / 64.0
    v = 0.0
    for i in range(64):
        d = x[i] - mean
        v += d * d
    sd = math.sqrt(v / 63.0)
    d2 = 0.0
    for t in range(1, 63):
        a = x[t] - (x[t - 1] + x[t + 1]) * 0.5
        if a < 0.0:
            a = -a
        if a > d2:
            d2 = a
    dev = 0.0
    for i in range(64):
        a = x[i] - mean
        if a < 0.0:
            a = -a
        if a > dev:
            dev = a
    P = [0.0] * 64
    P[0] = x[0]
    for i in range(1, 64):
        P[i] = P[i - 1] + x[i]
    tot = P[63]
    sp = 0.0
    for k in range(8, 57):
        m1 = P[k - 1] / k
        m2 = (tot - P[k - 1]) / (64 - k)
        a = m2 - m1
        if a < 0.0:
            a = -a
        if a > sp:
            sp = a
    es = []
    for q in range(4):
        e = 0.0
        for t in range(16 * q + 1, 16 * q + 16):
            d = x[t] - x[t - 1]
            e += d * d
        es.append(e)
    emax, emin = es[0], es[0]
    for e in es[1:]:
        if e > emax:
            emax = e
        if e < emin:
            emin = e
    lrq = math.log((emax + 1e-9) / (emin + 1e-9))
    c1 = c2 = 0
    prev = (x[0] - mean) >= 0.0
    for t in range(1, 64):
        cur = (x[t] - mean) >= 0.0
        if cur != prev:
            if t <= 31:
                c1 += 1
            else:
                c2 += 1
            prev = cur
    return [d2, dev, sp, lrq, float(abs(c2 - c1)), sd, mean, d2 * d2, dev * dev, sp * sp]


def main():
    json.load(open(sys.argv[1]))
    X = b"".join(records(sys.argv[2]))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    F = np.array([feats(X[64 * i:64 * i + 64]) for i in range(n)])
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b0 = 0.0
    m = np.zeros(NF)
    v = np.zeros(NF)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b0)))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b0 -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # tune the threshold on the card's tuning split: last 20% of the train rows, file order
    ts = int(n * 4 // 5)
    score = Z @ w + b0
    best_thr, best_acc = 0.0, -1.0
    for thr in [round(-1.0 + 0.05 * i, 2) for i in range(41)]:
        acc = float(((score[ts:] > thr).astype(np.int64) == y[ts:].astype(np.int64)).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    wf = w / sd
    bf = float(b0 - np.sum(w * mu / sd) - best_thr)
    out = struct.pack("<ii", MAGIC, NF) + wf.astype("<f8").tobytes() + struct.pack("<d", bf)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 10 hand-crafted anomaly features per 64-byte window (identical operation
 * order to train.py's feats(), IEEE doubles) and thresholds a linear score.
 * Weights: int32 magic 0x31464541, int32 NF(=10), double w[NF], double bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 10
#define MAGIC 0x31464541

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

static double fabs_(double a) { return a < 0.0 ? -a : a; }

static void features(const unsigned char *b, double *f, const double *w, double bf) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    double s = 0.0;
    for (int i = 0; i < 64; i++) s += x[i];
    double mean = s / 64.0;
    double v = 0.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; v += d * d; }
    double sd = sqrt(v / 63.0);
    double d2 = 0.0;
    for (int t = 1; t < 63; t++) {
        double a = x[t] - (x[t - 1] + x[t + 1]) * 0.5;
        a = fabs_(a);
        if (a > d2) d2 = a;
    }
    double dev = 0.0;
    for (int i = 0; i < 64; i++) {
        double a = fabs_(x[i] - mean);
        if (a > dev) dev = a;
    }
    double P[64];
    P[0] = x[0];
    for (int i = 1; i < 64; i++) P[i] = P[i - 1] + x[i];
    double tot = P[63], sp = 0.0;
    for (int k = 8; k <= 56; k++) {
        double m1 = P[k - 1] / k;
        double m2 = (tot - P[k - 1]) / (64 - k);
        double a = fabs_(m2 - m1);
        if (a > sp) sp = a;
    }
    double es[4];
    for (int q = 0; q < 4; q++) {
        double e = 0.0;
        for (int t = 16 * q + 1; t < 16 * q + 16; t++) {
            double d = x[t] - x[t - 1];
            e += d * d;
        }
        es[q] = e;
    }
    double emax = es[0], emin = es[0];
    for (int q = 1; q < 4; q++) {
        if (es[q] > emax) emax = es[q];
        if (es[q] < emin) emin = es[q];
    }
    double lrq = log((emax + 1e-9) / (emin + 1e-9));
    int c1 = 0, c2 = 0;
    int prev = (x[0] - mean) >= 0.0;
    for (int t = 1; t < 64; t++) {
        int cur = (x[t] - mean) >= 0.0;
        if (cur != prev) {
            if (t <= 31) c1++; else c2++;
            prev = cur;
        }
    }
    f[0] = d2; f[1] = dev; f[2] = sp; f[3] = lrq; f[4] = (double)(c2 > c1 ? c2 - c1 : c1 - c2);
    f[5] = sd; f[6] = mean; f[7] = d2 * d2; f[8] = dev * dev; f[9] = sp * sp;
    (void)w; (void)bf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 8 * (NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    double w[NF], bf;
    memcpy(w, wb + 8, 8 * NF);
    memcpy(&bf, wb + 8 + 8 * NF, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[NF];
        features(xi, f, w, bf);
        double s = bf;
        for (int j = 0; j < NF; j++) s += w[j] * f[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```