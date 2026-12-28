```hypothesis
Family: label-statfeat — a small set of robust statistical features (median-anchored
spike magnitudes and their gap, half-window mean shift, first/second difference energy,
zero crossings, std, CUSUM drift, max/min offsets) fed into a standardized logistic
classifier. Why it should win: the three injected anomaly types (spike ±8sd, level
shift +6sd, frequency change) are exactly captured by these features regardless of
where in the 64-sample window they occur, while label-linear must learn position-
specific byte tables and generalizes weakly across positions and phases. The model is
tiny (11 floats), so inference is far cheaper per item than the table dot product over
64×256 entries. Falsification: if dev accuracy of statfeat does not exceed the
label-linear dev accuracy (or match it at clearly lower ns/item), the feature set is
not capturing the anomaly types and the family should be dropped.
```
```python
"""label-statfeat: robust statistical features + standardized logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
Features (per 64-sample window, samples as floats):
  f0  max |x - median|
  f1  second-largest |x - median|
  f2  f0 - f1                (spike: one isolated huge deviation)
  f3  |mean(last half) - mean(first half)|   (level shift)
  f4  mean |first difference|
  f5  mean |second difference|               (frequency change)
  f6  zero crossings of (x - mean)
  f7  std
  f8  max |cumulative sum of (x - median)| / d   (CUSUM drift)
  f9  max - median
  f10 median - min
Weights file: int32 magic 0x46454131, d, nf, 0; then float32 mu[nf], sd[nf], W[nf], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 2000000, 2000
MAGIC = 0x46454131
NF = 11


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    med = np.median(X, axis=1)
    ad = np.abs(X - med[:, None])
    part = np.partition(ad, -2, axis=1)
    f0, f1 = part[:, -1], part[:, -2]
    half = d // 2
    f3 = np.abs(X[:, half:].mean(1) - X[:, :half].mean(1))
    f4 = np.abs(np.diff(X, axis=1)).mean(1)
    f5 = np.abs(np.diff(X, 2, axis=1)).mean(1)
    s = np.sign(X - X.mean(1, keepdims=True))
    f6 = (np.diff(s, axis=1) != 0).sum(1).astype(np.float64)
    f7 = X.std(1)
    cs = np.cumsum(X - med[:, None], axis=1)
    f8 = np.abs(cs).max(1) / d
    f9 = X.max(1) - med
    f10 = med - X.min(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((NF, C), np.float32)
    b = np.zeros(C, np.float32)
    m = [np.zeros_like(W), np.zeros_like(b)]
    v = [np.zeros_like(W), np.zeros_like(b)]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, p in enumerate((W, b)):
                m[i] *= 0.9; m[i] += 0.1 * grads[i]
                v[i] *= 0.999; v[i] += 0.001 * grads[i] * grads[i]
                p -= LR * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, NF, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statfeat: robust statistical features + logistic classifier.
 * ./infer weights.bin in.rec N  -> N one-byte class records.
 * Weights: int32 magic 0x46454131, d, nf, 0; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11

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

static int cmp_f(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* compute the NF features of one window; d must be <= 65536 */
static void features(const unsigned char *x, int d, float *f) {
    static float buf[65536];
    float med, mean = 0.0f, var = 0.0f, first_half = 0.0f, second_half = 0.0f;
    float d1 = 0.0f, d2 = 0.0f, cusum = 0.0f, cusum_max = 0.0f;
    float mn = 1e30f, mx = -1e30f, top1 = 0.0f, top2 = 0.0f;
    int zc = 0, half = d / 2;
    for (int i = 0; i < d; i++) {
        float v = (float)x[i];
        buf[i] = v; mean += v;
        if (i < half) first_half += v; else second_half += v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    mean /= d;
    qsort(buf, d, sizeof(float), cmp_f);
    med = (d & 1) ? buf[d / 2] : 0.5f * (buf[d / 2 - 1] + buf[d / 2]);
    for (int i = 0; i < d; i++) {
        float v = (float)x[i], a = v - med, dev = v - mean;
        float aa = a < 0 ? -a : a;
        if (aa > top1) { top2 = top1; top1 = aa; } else if (aa > top2) top2 = aa;
        var += dev * dev;
        if (i > 0) {
            float dd = v - (float)x[i - 1];
            d1 += dd < 0 ? -dd : dd;
        }
        if (i > 1) {
            float sd2 = v - 2.0f * (float)x[i - 1] + (float)x[i - 2];
            d2 += sd2 < 0 ? -sd2 : sd2;
        }
        if (i > 0 && ((dev > 0) != ((float)x[i - 1] - mean > 0))) zc++;
        cusum += a;
        if (cusum < 0) cusum = -cusum;
        if (cusum > cusum_max) cusum_max = cusum;
    }
    f[0] = top1;
    f[1] = top2;
    f[2] = top1 - top2;
    f[3] = second_half / (d - half) - first_half / half;
    if (f[3] < 0) f[3] = -f[3];
    f[4] = d1 / (d > 1 ? d - 1 : 1);
    f[5] = d2 / (d > 2 ? d - 2 : 1);
    f[6] = (float)zc;
    f[7] = (float)sqrt(var / d);
    f[8] = cusum_max / d;
    f[9] = mx - med;
    f[10] = med - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], C = hd[3];
    if (nf != NF || C < 1 || C > 256 || d < 3 || d > 65536 ||
        nw != 16 + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[NF], s[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int c = 0; c < C; c++) {
            float sc = b[c];
            for (int j = 0; j < NF; j++) sc += (f[j] - mu[j]) / sd[j] * W[(long)j * C + c];
            s[c] = sc;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```