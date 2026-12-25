```hypothesis
Family: label-statfeat — a fixed robust-statistics feature extractor (spike score, level-shift score, curvature energy, amplitude, outlier-from-median) fed into a small logistic model, exported as a weights file the C side can score feature-for-feature.
Why: the anomalies are injected, structured events (±8 sd point spike, +6 sd sustained level shift, frequency change), so a handful of hand-built robust features aligned to those event types should separate classes almost linearly, unlike label-linear which must learn 256-entry-per-byte tables from 4000 noisy windows. Features are computed identically in Python and C from the dequantized bytes, so training (seconds, deterministic) and inference (a few hundred flops/item) are both cheap.
Result that would show it fails: dev accuracy at or below label-linear / majority, i.e. the feature set misses one of the anomaly types or the noise swamps the robust statistics.
```
```python
"""label-statfeat: robust statistical features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features per record (dequantized z = x*8/255 - 4):
  0: max |z_i - (z_{i-1}+z_{i+1})/2|              (point spike)
  1: max over t of |mean(z[t-b:t]) - mean(z[t:t+b])|, b = max(2, n/8)   (level shift)
  2: sqrt(mean of squared second differences)      (frequency change)
  3: std(z)                                        (amplitude)
  4: max |z_i - median(z)|                         (outlier / shift robust check)
Standardized on train stats; full-batch gradient descent, L2. Exported: magic 'FTR1', int32 F, C, d;
float32 mu[F], inv[F], W[C][F] (class-major), b[C]."""
import json, struct, sys

import numpy as np

F = 5
MAGIC = 0x31525446  # 'FTR1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats_one(x):
    n = len(x)
    z = x.astype(np.float64) * (8.0 / 255.0) - 4.0
    if n >= 3:
        d1 = np.empty(n)
        d1[1:-1] = z[1:-1] - 0.5 * (z[:-2] + z[2:])
        d1[0] = z[0] - z[1]
        d1[-1] = z[-1] - z[-2]
        f0 = np.abs(d1).max()
        q = z[2:] - 2.0 * z[1:-1] + z[:-2]
        f2 = np.sqrt((q * q).mean())
    else:
        f0, f2 = 0.0, 0.0
    b = max(2, n // 8)
    if n >= 2 * b:
        cs = np.concatenate(([0.0], np.cumsum(z)))
        m = cs[t + b:b + t] - cs[t:b + t]  # placeholder, replaced below
        best = 0.0
        for t in range(b, n - b + 1):
            a1 = cs[t] - cs[t - b]
            a2 = cs[t + b] - cs[t]
            d = abs(a1 - a2) / b
            if d > best:
                best = d
        f1 = best
    else:
        f1 = 0.0
    mu, sd = z.mean(), z.std()
    f3 = sd
    f4 = np.abs(z - np.median(z)).max() if n else 0.0
    return np.array([f0, f1, f2, f3, f4], dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = np.stack([feats_one(X[i]) for i in range(len(X))])
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (Xf - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    W = np.zeros((C, F + 1))
    lr, l2, steps = 0.5, 1e-3, 4000
    n = len(Z)
    for _ in range(steps):
        S = Z @ W.T
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        W -= lr * (G.T @ Z + l2 * W)
        W[:, -1] -= 0.0  # no L2 on bias handled via column inclusion above; keep simple
    Wf = W[:, :F]
    b = W[:, F]
    out = struct.pack("<4i", MAGIC, F, C, d)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statfeat: robust statistical features + logistic head. ./infer weights.bin in.rec N
 * Output: one byte per record, the argmax class (first max wins). Format: see train.py. */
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

#define NF 5

static void feats(const unsigned char *x, int n, double *f) {
    double *z = malloc(sizeof(double) * (n ? n : 1));
    for (int i = 0; i < n; i++) z[i] = x[i] * (8.0 / 255.0) - 4.0;
    double f0 = 0, f2 = 0, f1 = 0, f3 = 0, f4 = 0;
    if (n >= 3) {
        for (int i = 0; i < n; i++) {
            double r = (i == 0) ? z[0] - z[1] : (i == n - 1) ? z[n - 1] - z[n - 2]
                       : z[i] - 0.5 * (z[i - 1] + z[i + 1]);
            if (fabs(r) > f0) f0 = fabs(r);
        }
        double s2 = 0;
        for (int i = 2; i < n; i++) {
            double q = z[i] - 2.0 * z[i - 1] + z[i - 2];
            s2 += q * q;
        }
        f2 = sqrt(s2 / (n - 2));
    }
    int b = n / 8; if (b < 2) b = 2;
    if (n >= 2 * b) {
        double *cs = malloc(sizeof(double) * (n + 1));
        cs[0] = 0;
        for (int i = 0; i < n; i++) cs[i + 1] = cs[i] + z[i];
        for (int t = b; t + b <= n; t++) {
            double d = fabs((cs[t] - cs[t - b]) - (cs[t + b] - cs[t])) / b;
            if (d > f1) f1 = d;
        }
        free(cs);
    }
    double m = 0;
    for (int i = 0; i < n; i++) m += z[i];
    m /= n;
    double v = 0;
    for (int i = 0; i < n; i++) v += (z[i] - m) * (z[i] - m);
    f3 = n ? sqrt(v / n) : 0.0;
    /* median */
    if (n) {
        double *s = malloc(sizeof(double) * n);
        memcpy(s, z, sizeof(double) * n);
        for (int i = 1; i < n; i++) { double key = s[i]; int j = i - 1;
            while (j >= 0 && s[j] > key) { s[j + 1] = s[j]; j--; } s[j + 1] = key; }
        double med = (n % 2) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
        for (int i = 0; i < n; i++) if (fabs(z[i] - med) > f4) f4 = fabs(z[i] - med);
        free(s);
    }
    f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3; f[4] = f4;
    free(z);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31525446) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F != NF || C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * (F + F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *inv = mu + F;
    const float *W = inv + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[256];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += W[(long)c * F + j] * (f[j] - mu[j]) * inv[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```