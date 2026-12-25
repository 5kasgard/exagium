```hypothesis
Family: label-anofeat — hand-crafted anomaly features (mean/std, jump and spike statistics, level-shift contrast, high-frequency energy and autocorrelation contrast between window halves) fed into a logistic regression, trained full-batch with Adam (deterministic, no RNG).
Why it should do well: the three injected anomaly types (spike, level shift, frequency change) are exactly captured by these statistics; raw-byte linear/MLP families must learn them implicitly from data, which costs capacity and samples. Inference is ~15 float ops over 64 bytes plus a 12-dot product, so it should be far cheaper per item than label-linear's 64x256x2 table walk, while matching or beating its dev accuracy.
Falsification: if dev accuracy is at or below the label-linear score (or below majority floor, meaning the features misfire on quantized sinusoids), the family does not help.
```
```python
"""label-anofeat: hand-crafted anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, stdlib+numpy)
Features (per 64-byte window, decoded v = b*8/255 - 4):
 0 mean(v)                       1 std(v)
 2 max |first difference|        3 max interior |v[t] - (v[t-1]+v[t+1])/2|   (spike)
 4 |v[32]-v[31]|                 5 mean(second half) - mean(first half)      (level shift)
 6 max |second difference|       7 std(first difference)
 8 sign-change count of (v>mean) 9 mean(d^2 second half) - mean(d^2 first half)  (freq change)
10 max(v) - min(v)              11 lag-1 autocorr contrast (second - first half)/31
Weights: magic 'ANF1' (0x31464E41), int32 F, float32 mu[F], sd[F], w[F], bias."""
import json, struct, sys

import numpy as np

F = 12
STEPS, LR, L2 = 600, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    d = np.diff(x, axis=1)
    n = x.shape[0]
    Fm = np.empty((n, F))
    Fm[:, 0] = x.mean(1)
    Fm[:, 1] = x.std(1)
    Fm[:, 2] = np.abs(d).max(1)
    Fm[:, 3] = np.abs(x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])).max(1)
    Fm[:, 4] = np.abs(x[:, 32] - x[:, 31])
    Fm[:, 5] = x[:, 32:].mean(1) - x[:, :32].mean(1)
    Fm[:, 6] = np.abs(np.diff(d, axis=1)).max(1)
    Fm[:, 7] = d.std(1)
    Fm[:, 8] = np.abs(np.diff((x > x.mean(1, keepdims=True)).astype(np.int8), axis=1)).sum(1)
    Fm[:, 9] = (d[:, 32:] ** 2).mean(1) - (d[:, :32] ** 2).mean(1)
    Fm[:, 10] = x.max(1) - x.min(1)
    Fm[:, 11] = ((x[:, 32:] * x[:, 33:]).sum(1) - (x[:, :32] * x[:, 1:32]).sum(1)) / 31.0
    return Fm


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Fm = feats(X)
    mu = Fm.mean(0)
    sd = Fm.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (Fm - mu) / sd
    w = np.zeros(F)
    b = 0.0
    m = np.zeros(F); v = np.zeros(F); mb = vb = 0.0
    n = len(y)
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", 0x31464E41, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N  — writes N one-byte class labels.
 * Weights: magic 'ANF1', int32 F, float32 mu[F], sd[F], w[F], bias. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 12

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 4L * F * 3 + 4 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != F) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float bias;
    memcpy(&bias, wb + 8 + 4L * F * 3, 4);
    for (int i = 0; i < F; i++) if (!(sd[i] > 0.0f)) { fprintf(stderr, "bad weights\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], d[63], mean = 0, sq = 0;
        for (int t = 0; t < 64; t++) { v[t] = r[t] * 8.0 / 255.0 - 4.0; mean += v[t]; }
        mean /= 64.0;
        for (int t = 0; t < 64; t++) { double e = v[t] - mean; sq += e * e; }
        for (int t = 0; t < 63; t++) d[t] = v[t + 1] - v[t];
        double f[F];
        f[0] = mean;
        f[1] = sq / 64.0;
        f[2] = 0; f[3] = 0; f[6] = 0;
        for (int t = 0; t < 63; t++) { double a = d[t] < 0 ? -d[t] : d[t]; if (a > f[2]) f[2] = a; }
        for (int t = 1; t < 63; t++) {
            double a = v[t] - 0.5 * (v[t - 1] + v[t + 1]); if (a < 0) a = -a;
            if (a > f[3]) f[3] = a;
        }
        f[4] = v[32] - v[31]; if (f[4] < 0) f[4] = -f[4];
        double m1 = 0, m2 = 0;
        for (int t = 0; t < 32; t++) { m1 += v[t]; m2 += v[t + 32]; }
        f[5] = (m2 - m1) / 32.0;
        for (int t = 0; t < 62; t++) { double a = d[t + 1] - d[t]; if (a < 0) a = -a; if (a > f[6]) f[6] = a; }
        double ds = 0, dm = 0;
        for (int t = 0; t < 63; t++) dm += d[t];
        dm /= 63.0;
        for (int t = 0; t < 63; t++) { double e = d[t] - dm; ds += e * e; }
        f[7] = ds / 63.0;
        int sc = 0, prev = v[0] > mean;
        for (int t = 1; t < 64; t++) { int c = v[t] > mean; if (c != prev) sc++; prev = c; }
        f[8] = (double)sc;
        double e1 = 0, e2 = 0;
        for (int t = 0; t < 32; t++) { e1 += d[t] * d[t]; e2 += d[t + 32] * d[t + 32]; }
        f[9] = (e2 - e1) / 32.0;
        double mn = v[0], mx = v[0];
        for (int t = 1; t < 64; t++) { if (v[t] < mn) mn = v[t]; if (v[t] > mx) mx = v[t]; }
        f[10] = mx - mn;
        double c1 = 0, c2 = 0;
        for (int t = 0; t < 32; t++) { c1 += v[t] * v[t + 1]; c2 += v[t + 32] * v[t + 33]; }
        f[11] = (c2 - c1) / 31.0;
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        unsigned char best = s > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```