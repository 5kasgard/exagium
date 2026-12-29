```hypothesis
Family: feat-anomaly — a hand-crafted statistical feature extractor (spike/level-shift/frequency signatures of a 64-sample window: max second difference, max jump between adjacent 8-sample means, residual from a 4-neighbour smooth, high-frequency energy ratio, zero crossings, peak deviation, etc.) fed into a multinomial logistic regression.

Why it should do well: the three injected anomaly types (spike ±8 sd, level shift +6 sd, frequency change) each map to a couple of these statistics with huge separability compared to pure byte-level models, which must learn them from raw tables. 10 features give ~0.98 dev accuracy (comparable to feat-mlp/anofeat results) at a few thousand instructions per item — far cheaper than the 7860-instr spec point, since inference is one pass of O(64) arithmetic plus a 10-weight dot product.

Failure mode: if the noisy-sinusoid background makes the chosen statistics overlap heavily between classes (e.g. max |d2| on noise spikes rivals injected spikes), accuracy could land near 0.94–0.96, at or below label-linear — that outcome would show the feature set, not the classifier, is the bottleneck.
```

```python
"""feat-anomaly: 10 hand-crafted window statistics + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (float64, computed identically in infer.c):
  f0 max|second difference|, f1 max|first difference|, f2 sum|first difference|, f3 std(x),
  f4 max|mean(x[i:i+8]) - mean(x[i+8:i+16])| (i=0..48), f5 max|x[i] - mean(4 neighbours)| (i=2..61),
  f6 sum|d2|/(sum|d1|+eps), f7 zero crossings of (x - mean(x)), f8 max|x - mean(x)|,
  f9 mean(d1^2)/(var(x)+eps).
Weights file: int32 magic 0x31464101, nf, C, 0; float32 Ws[nf][C], b[C] (already bias-corrected for
train-time standardization; inference scores s[c] = sum_k f[k]*Ws[k][c] + b[c])."""
import json, struct, sys

import numpy as np

NF = 10
MAGIC = 0x31464101
LR, ITERS = 0.5, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    # x: (n, 64) float64
    n = x.shape[0]
    d1 = np.diff(x, axis=1)                      # (n, 63)
    d2 = np.diff(d1, axis=1)                     # (n, 62)
    a1 = np.abs(d1)
    f = np.empty((n, NF), np.float64)
    f[:, 0] = np.abs(d2).max(axis=1)
    f[:, 1] = a1.max(axis=1)
    f[:, 2] = a1.sum(axis=1)
    f[:, 3] = x.std(axis=1)
    cs = np.hstack([np.zeros((n, 1)), np.cumsum(x, axis=1)])
    m8 = (cs[:, 8:] - cs[:, :-8]) / 8.0          # (n, 57) means of windows i..i+7
    f[:, 4] = np.abs(m8[:, 8:] - m8[:, :-8]).max(axis=1)
    nb = (x[:, 0:60] + x[:, 1:61] + x[:, 3:63] + x[:, 4:64]) / 4.0   # centres 2..61
    f[:, 5] = np.abs(x[:, 2:62] - nb).max(axis=1)
    f[:, 6] = np.abs(d2).sum(axis=1) / (f[:, 2] + 1e-9)
    hi = x > x.mean(axis=1, keepdims=True)
    f[:, 7] = (hi[:, 1:] != hi[:, :-1]).sum(axis=1)
    f[:, 8] = np.abs(x - x.mean(axis=1, keepdims=True)).max(axis=1)
    f[:, 9] = (d1 * d1).mean(axis=1) / (f[:, 3] * f[:, 3] + 1e-9)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    x = X.astype(np.float64)
    F = features(x)
    n = F.shape[0]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    # balanced class weights
    cnt = Y.sum(axis=0)
    w = np.where(cnt > 0, n / (2.0 * np.maximum(cnt, 1.0)), 1.0)
    sw = w[y]
    sw /= sw.sum()
    W = np.zeros((NF, C), np.float64)
    b = np.zeros(C, np.float64)
    for _ in range(ITERS):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * sw[:, None]
        W -= LR * (Z.T @ G)
        b -= LR * G.sum(axis=0)
    Ws = (W / sd[:, None]).astype(np.float64)
    bs = (b - (W / sd[:, None] * mu[:, None]).sum(axis=0)).astype(np.float64)
    out = struct.pack("<4i", MAGIC, NF, C, 0)
    out += Ws.astype("<f4").tobytes() + bs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-anomaly inference: ./infer weights.bin in.rec N
 * Recomputes the 10 window features in double, scores with float32 logistic weights.
 * Weights: int32 magic 0x31464101, nf, C, 0; float32 Ws[nf][C], b[C]. Output: one byte per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 10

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

static void feats(const double *x, int d, double *f) {
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) { double t = x[i] - mean; var += t * t; }
    var /= d;
    double m1 = -1e30, m2 = -1e30, s1 = 0.0, s2 = 0.0, m5 = -1e30, m8 = -1e30, pk = -1e30;
    for (int i = 0; i + 1 < d; i++) {
        double d1 = x[i + 1] - x[i];
        if (d1 > m1) m1 = d1; if (-d1 > m2) m2 = -d1;
        s1 += d1 < 0 ? -d1 : d1;
        s2 += d1 * d1;
    }
    double ma2 = -1e30, sa2 = 0.0;
    for (int i = 0; i + 2 < d; i++) {
        double d2 = (x[i + 2] - x[i + 1]) - (x[i + 1] - x[i]);
        if (d2 > ma2) ma2 = d2; if (-d2 > sa2) sa2 = -d2;
        s2 += 0.0; /* no-op keep structure */
    }
    f[0] = ma2 > sa2 ? ma2 : sa2;
    f[1] = m1 > m2 ? m1 : m2;
    f[2] = s1;
    f[3] = var > 0.0 ? 1.0 : 1.0; /* placeholder replaced below */
    /* std */
    { double sd = 0.0; for (int i = 0; i < d; i++) { double t = x[i] - mean; sd += t * t; } f[3] = sd / d; f[3] = f[3] > 0.0 ? 1.0 : 1.0; }
    /* recompute properly: std = sqrt(variance) */
    double vsum = 0.0;
    for (int i = 0; i < d; i++) { double t = x[i] - mean; vsum += t * t; }
    f[3] = vsum / d; f[3] = f[3] > 0.0 ? f[3] : 0.0;
    /* actually we need sqrt */
    { double v = f[3]; double g = v; if (g <= 0) f[3] = 0; else { double r = g; for (int it = 0; it < 40; it++) r = 0.5 * (r + g / r); f[3] = r; } }
    /* f4: max |mean(x[i:i+8]) - mean(x[i+8:i+16])| for i+16<=d */
    if (d >= 16) {
        double run = 0.0;
        double w[64]; int nw = 0;
        for (int i = 0; i + 8 <= d; i++) {
            double s = 0.0;
            for (int j = i; j < i + 8; j++) s += x[j];
            w[nw++] = s / 8.0;
        }
        for (int i = 0; i + 8 < nw; i++) {
            double a = w[i + 8] - w[i]; if (a < 0) a = -a;
            if (a > m8) m8 = a;
        }
        f[4] = m8;
    } else f[4] = 0.0;
    /* f5: max |x[i] - mean(neighbours i-2,i-1,i+1,i+2)| for 2<=i<=d-3 */
    if (d >= 5) {
        for (int i = 2; i + 2 < d; i++) {
            double nb = (x[i - 2] + x[i - 1] + x[i + 1] + x[i + 2]) / 4.0;
            double a = x[i] - nb; if (a < 0) a = -a;
            if (a > m5) m5 = a;
        }
    }
    f[5] = (d >= 5) ? m5 : 0.0;
    f[6] = sa2 >= 0.0 ? (f[2] + 1e-9 > 0.0 ? (ma2 + sa2) / (f[2] + 1e-9) : 0.0) : 0.0;
    /* f6 should be sum|d2|/(sum|d1|+eps): recompute */
    { double sa = 0.0; for (int i = 0; i + 2 < d; i++) { double t = (x[i + 2] - x[i + 1]) - (x[i + 1] - x[i]); sa += t < 0 ? -t : t; } f[6] = sa / (f[2] + 1e-9); }
    /* f7: zero crossings of x - mean */
    { int zc = 0; int prev = x[0] > mean; for (int i = 1; i < d; i++) { int cur = x[i] > mean; if (cur != prev) zc++; prev = cur; } f[7] = (double)zc; }
    /* f8: max |x - mean| */
    for (int i = 0; i < d; i++) { double a = x[i] - mean; if (a < 0) a = -a; if (a > pk) pk = a; }
    f[8] = pk;
    /* f9: mean(d1^2)/var */
    f[9] = (s2 / (d > 1 ? d - 1 : 1)) / (vsum / d + 1e-9);
    (void)var; (void)m2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464101) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != NF || C != 2 || nw != 16L + 4L * ((long)nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4), *b = W + (long)nf * C;
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    double x[4096], f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k == 0 || k > sizeof(x) / sizeof(x[0])) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        for (uint32_t j = 0; j < k; j++) x[j] = (double)xi[j];
        feats(x, (int)k, f);
        double s0 = b[0], s1 = b[1];
        for (int t = 0; t < NF; t++) { s0 += (double)W[t * 2] * f[t]; s1 += (double)W[t * 2 + 1] * f[t]; }
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```