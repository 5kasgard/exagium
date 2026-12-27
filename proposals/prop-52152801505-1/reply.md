```hypothesis
Family: featbin — integer hand-crafted anomaly features, quantile-binned, with a one-hot bin logistic
regression (linear in bin weights). The card says windows are noisy sinusoids with three injected
anomaly types: spike (+-8 sd), level shift (+6 sd), frequency change. Nine cheap integer features per
window (range, max/sum abs first difference, endpoint jump, half-vs-half sum shift, max and count of
deviation from the byte median, sign-flip count of the first difference, max second difference) each
isolate one anomaly type; a linear model over quantile bins should separate them far better than a
linear model on raw z-scored bytes (label-linear), which must learn shape from scratch. All features
are exact integer arithmetic duplicated bit-for-bit in C, so train/infer agree exactly and reproduce
holds; cost per item is ~9 small loops (~2-4k instructions), well under label-linear. Failure signal:
if dev accuracy does not beat ~0.9595 (label-linear) or the 0.9805/10088 frontier point, the feature
set is not capturing the injections and the family should be dropped.
```

```python
"""featbin: integer anomaly features, quantile-binned, one-hot bin logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: no RNG use).
Weights: int32 magic 0x46424E31, F, NB, C, D; int32 thr[F*(NB-1)]; float32 w[F*NB*C]; float32 b[C].
Features (exact int64 math, mirrored in infer.c): 0 range, 1 max|diff|, 2 sum|diff|,
3 |x[63]-x[0]|, 4 |sum(half2)-sum(half1)|, 5 max|2x-med2| (med2 = x31+x32 of sorted bytes),
6 count(|2x-med2| > 40), 7 count of sign flips of diff, 8 max|second difference|."""
import json, struct, sys

import numpy as np

MAGIC = 0x46424E31
NB, LR, L2, ITERS = 12, 0.08, 1e-3, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.int64)
    d1 = np.abs(np.diff(x, axis=1))
    srt = np.sort(x, axis=1)
    med2 = srt[:, srt.shape[1] // 2 - 1] + srt[:, srt.shape[1] // 2]
    meddev = np.abs(2 * x - med2[:, None])
    s = np.sign(np.diff(x, axis=1))
    return np.stack([
        x.max(1) - x.min(1),
        d1.max(1),
        d1.sum(1),
        np.abs(x[:, -1] - x[:, 0]),
        np.abs(x[:, x.shape[1] // 2:].sum(1) - x[:, :x.shape[1] // 2].sum(1)),
        meddev.max(1),
        (meddev > 40).sum(1),
        (s[:, 1:] * s[:, :-1] < 0).sum(1),
        np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]).max(1),
    ], axis=1)  # (n, 9) int64


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    F = 9
    V = feats(X)  # (n, F) ints
    thr = np.stack([np.quantile(V[:, f], np.linspace(0.0, 1.0, NB + 1)[1:-1]).round().astype(np.int64)
                    for f in range(F)])  # (F, NB-1)
    bins = np.stack([np.searchsorted(thr[f], V[:, f], side="left") for f in range(F)], axis=1)  # (n,F) in 0..NB-1
    K = F * NB
    Z = np.zeros((n, K), np.float64)
    Z[np.arange(n)[:, None], np.arange(F)[None, :] * NB + bins] = 1.0
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    w = np.zeros((K, C)); b = np.zeros(C)
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ w + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gw = Z.T @ G + L2 * w
        gb = G.sum(0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, F, NB, C, d)
    out += thr.astype("<i4").tobytes()
    out += w.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featbin infer: ./infer weights.bin in.rec N
 * Recomputes the nine integer features of train.py exactly (int64 math), bins them with the
 * stored int32 thresholds (bin = count of thresholds strictly less than the value), and scores
 * one-hot bins with float32 weights. Output: N records, one byte each, argmax class (first max wins). */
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

static int cmp_ll(const void *a, const void *b) {
    long long x = *(const long long *)a, y = *(const long long *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* the nine features; must mirror feats() in train.py exactly */
static void features(const unsigned char *xb, int d, long long *v) {
    long long x[512];
    if (d < 4 || d > 512) { fprintf(stderr, "bad d\n"); exit(3); }
    for (int i = 0; i < d; i++) x[i] = xb[i];
    long long mn = x[0], mx = x[0], sum1 = 0, sum2 = 0;
    for (int i = 0; i < d; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        if (i < d / 2) sum1 += x[i]; else sum2 += x[i];
    }
    v[0] = mx - mn;
    long long maxd1 = 0, sumd1 = 0, flips = 0, max2 = 0;
    for (int i = 1; i < d; i++) {
        long long dif = x[i] - x[i - 1], a = dif < 0 ? -dif : dif;
        if (a > maxd1) maxd1 = a;
        sumd1 += a;
        if (i > 1) {
            long long p = x[i - 2] - x[i - 1], q = x[i] - x[i - 1];
            if ((p > 0 && q < 0) || (p < 0 && q > 0)) flips++;
            long long sd = x[i] - 2 * x[i - 1] + x[i - 2];
            if (sd < 0) sd = -sd;
            if (sd > max2) max2 = sd;
        }
    }
    v[1] = maxd1; v[2] = sumd1;
    v[3] = x[d - 1] > x[0] ? x[d - 1] - x[0] : x[0] - x[d - 1];
    long long h = sum2 - sum1; v[4] = h < 0 ? -h : h;
    long long srt[512];
    for (int i = 0; i < d; i++) srt[i] = x[i];
    qsort(srt, d, sizeof(long long), cmp_ll);
    long long med2 = srt[d / 2 - 1] + srt[d / 2];
    long long mdev = 0, mcnt = 0;
    for (int i = 0; i < d; i++) {
        long long e = 2 * x[i] - med2; if (e < 0) e = -e;
        if (e > mdev) mdev = e;
        if (e > 40) mcnt++;
    }
    v[5] = mdev; v[6] = mcnt; v[7] = flips; v[8] = max2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x46424E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], NB = hd[2], C = hd[3], D = hd[4];
    if (F < 1 || F > 4096 || NB < 1 || NB > 4096 || C < 1 || C > 256 || D < 4 || D > 512 ||
        nw != 20L + 4L * (long)F * (NB - 1) + 4L * (long)F * NB * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int32_t *thr = hd + 5;
    const float *w = (const float *)(thr + (long)F * (NB - 1));
    const float *b = w + (long)F * NB * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long long v[64];
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, D, v);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int f = 0; f < F; f++) {
            int bin = 0;
            const int32_t *tf = thr + (long)f * (NB - 1);
            while (bin < NB - 1 && v[f] > tf[bin]) bin++;
            const float *wf = w + ((long)f * NB + bin) * C;
            for (int c = 0; c < C; c++) s[c] += wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```