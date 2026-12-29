```hypothesis
Family: feat-anomaly-logistic — robust per-window anomaly features (curvature spike magnitudes, best-split level shift, half-window zero-crossing and high-frequency energy differences, variance ratio) fed to a deterministic full-batch IRLS logistic regression. The three injected anomaly types (spike, level shift, frequency change) are exactly what these features separate: spikes dominate the second-difference residual, level shifts dominate the best-split mean diff, and frequency changes move zero-crossing rate and high-frequency energy between halves. A pure signal-family model has no learned spatial structure to overfit and costs only ~9 arithmetic passes over 64 bytes per item, so it should be far cheaper than label-linear (493588 ins/item at 0.9860 was the best; anofeat-style features reached 0.9815 at ~7860). Target: >= 0.98 dev at a few thousand instructions per item. Failure sign: dev accuracy <= 0.97 (no better than existing feat families) would show the features miss the injected anomaly modes.
```
```python
"""feat-anomaly-logistic: robust handcrafted window features + IRLS logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (float64, computed identically in infer.c):
  0: largest |second difference| (spike)
  1: second largest |second difference|
  2: max |left-mean - right-mean| over splits with >=8 samples each (level shift)
  3: mean(first half) - mean(second half)
  4: zero-crossing rate first half - second half (frequency change)
  5: log(var first half / var second half)
  6: log(mean diff^2 first half / second half) (high-frequency energy)
  7: max |first difference|
Weights file: int32 magic 0x414E4631, int32 d, int32 nf; float64 mu[nf], sd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4631
MIN_SEG = 8


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):
    n = len(v)
    r = np.empty(n)
    r[1:-1] = (2.0 * v[1:-1] - v[:-2] - v[2:]) / 2.0
    r[0] = v[0] - v[1]
    r[-1] = v[-1] - v[-2]
    ar = np.abs(r)
    s1 = ar.max()
    s2 = np.partition(ar, -2)[-2] if n >= 2 else 0.0
    cs = np.cumsum(v)
    tot = cs[-1]
    best = 0.0
    for b in range(MIN_SEG, n - MIN_SEG + 1):
        d = abs(cs[b - 1] / b - (tot - cs[b - 1]) / (n - b))
        if d > best:
            best = d
    h = n // 2
    a, b2 = v[:h], v[h:2 * h] if 2 * h <= n else v[h:]
    f3 = a.mean() - v[h:].mean()
    zc1 = np.sum(v[:h - 1] * v[1:h] < 0) / max(h - 1, 1)
    zc2 = np.sum(v[h:-1] * v[h + 1:] < 0) / max(n - h - 1, 1)
    f4 = zc1 - zc2
    v1, v2 = a.var(), v[h:].var()
    f5 = np.log((v1 + 1e-6) / (v2 + 1e-6))
    d1 = np.diff(a) if h > 1 else np.zeros(1)
    d2 = np.diff(v[h:]) if n - h > 1 else np.zeros(1)
    f6 = np.log((np.mean(d1 * d1) + 1e-6) / (np.mean(d2 * d2) + 1e-6))
    dv = np.diff(v) if n > 1 else np.zeros(1)
    f7 = np.abs(dv).max() if len(dv) else 0.0
    return np.array([s1, s2, best, f3, f4, f5, f6, f7])


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    V = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = np.array([feats(v) for v in V])
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    Zb = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(nf + 1)
    lam = 1.0
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-np.clip(Zb @ w, -30, 30)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        g = Zb.T @ (p - y) + lam * w
        sw = p * (1 - p)
        H = Zb.T @ (Zb * sw[:, None]) + lam * np.eye(nf + 1)
        w = w - np.linalg.solve(H, g)
    out = struct.pack("<3i", MAGIC, d, nf)
    out += np.concatenate([mu, sd, w[:nf], w[nf:nf + 1]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-anomaly-logistic: ./infer weights.bin in.rec N
 * Recomputes the same robust features as train.py and applies the stored
 * standardization + logistic weights. Output: one byte per record (class).
 * Format: int32 magic 0x414E4631, int32 d, int32 nf; float64 mu[nf], sd[nf], w[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x414E4631
#define MIN_SEG 8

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

static void feats(const double *v, long n, double *f) {
    double *r = malloc(sizeof(double) * n);
    for (long i = 1; i < n - 1; i++) r[i] = (2.0 * v[i] - v[i - 1] - v[i + 1]) / 2.0;
    r[0] = v[0] - v[1]; r[n - 1] = v[n - 1] - v[n - 2];
    double s1 = 0.0, s2 = 0.0;
    for (long i = 0; i < n; i++) {
        double a = fabs(r[i]);
        if (a > s1) { s2 = s1; s1 = a; } else if (a > s2) s2 = a;
    }
    f[0] = s1; f[1] = s2;
    double tot = 0.0;
    for (long i = 0; i < n; i++) tot += v[i];
    double cs = 0.0, best = 0.0;
    for (long i = 0; i < n; i++) {
        cs += v[i];
        long b = i + 1;
        if (b >= MIN_SEG && n - b >= MIN_SEG) {
            double d = fabs(cs / b - (tot - cs) / (n - b));
            if (d > best) best = d;
        }
    }
    f[2] = best;
    long h = n / 2;
    double ma = 0.0, mb = 0.0;
    for (long i = 0; i < h; i++) ma += v[i];
    for (long i = h; i < n; i++) mb += v[i];
    ma /= h; mb /= (n - h);
    f[3] = ma - mb;
    double zc1 = 0.0, zc2 = 0.0;
    for (long i = 0; i + 1 < h; i++) if (v[i] * v[i + 1] < 0) zc1 += 1.0;
    for (long i = h; i + 1 < n; i++) if (v[i] * v[i + 1] < 0) zc2 += 1.0;
    f[4] = zc1 / (h > 1 ? h - 1 : 1) - zc2 / (n - h > 1 ? n - h - 1 : 1);
    double va = 0.0, vb = 0.0, da = 0.0, db = 0.0;
    for (long i = 0; i < h; i++) va += (v[i] - ma) * (v[i] - ma);
    for (long i = h; i < n; i++) vb += (v[i] - mb) * (v[i] - mb);
    va /= h; vb /= (n - h);
    for (long i = 0; i + 1 < h; i++) { double d = v[i + 1] - v[i]; da += d * d; }
    for (long i = h; i + 1 < n; i++) { double d = v[i + 1] - v[i]; db += d * d; }
    da /= (h > 1 ? h - 1 : 1); db /= (n - h > 1 ? n - h - 1 : 1);
    f[5] = log((va + 1e-6) / (vb + 1e-6));
    f[6] = log((da + 1e-6) / (db + 1e-6));
    double md = 0.0;
    for (long i = 0; i + 1 < n; i++) { double d = fabs(v[i + 1] - v[i]); if (d > md) md = d; }
    f[7] = md;
    free(r);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, nf;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (d < 1 || d > 65536 || nf < 1 || nf > 64 || nw != 12L + 24L * nf) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12), *sd = mu + nf,
                 *w = sd + nf, *bias = w + nf;
    double *v = malloc(sizeof(double) * d), *f = malloc(sizeof(double) * nf);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long j = 0; j < d; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        feats(v, d, f);
        double z = *bias;
        for (long j = 0; j < nf; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        putchar(out);
    }
    return 0;
}
```