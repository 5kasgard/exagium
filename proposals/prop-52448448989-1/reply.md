```hypothesis
Family: label-robustfeat — a feature-based linear classifier for anomaly windows. Instead of raw byte
tables (label-linear), train.py extracts 8 temporal/robust features per 64-sample window: mean/max
first difference (spikes, frequency change), window std, max deviation from mean (level shift),
max/mean residual from a rolling-median smooth (spikes), and second-difference statistics. A
standardized two-class logistic model is fit on these in float64 (full-batch Adam, no RNG, fully
deterministic). infer.c recomputes the identical features in C from the bytes and applies the linear
scoring. Robust residual features separate the three injected anomaly types from noisy sinusoids far
more directly than a per-byte linear table can, so dev accuracy should exceed label-linear at much
lower inference cost (8 features + 2 dot products vs 64 table lookups × C). If dev accuracy does not
beat label-linear (or at least match it below its ns/item), the temporal features are not capturing
the injected anomaly structure and the family fails.
```

```python
"""label-robustfeat: standardized robust temporal features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Weights: int32 magic 0x52465331, F (features), C (classes); float64 mu[F], sd[F], W[F][C], b[C].
Features (identical math in infer.c, float64):
 0 mean|v_i - v_{i-1}|  1 max|v_i - v_{i-1}|  2 std(v)  3 max|v_i - mean(v)|
 4 max|v_i - med5_i|    5 mean|v_i - med5_i|  6 frac(|d2|>0.5)  7 rms(d2)
where v = x/255*8 - 4 (inverse of the card's byte quantization), med5 = centered 5-wide rolling
median over i=2..61, d2 = second difference."""
import json, struct, sys

import numpy as np

MAGIC = 0x52465331
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = v.shape[0]
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    mean = v.mean(axis=1, keepdims=True)
    sw = np.lib.stride_tricks.sliding_window_view(v, 5, axis=1)  # (n, 60, 5)
    med = np.median(sw, axis=2)                                  # (n, 60)
    resid = v[:, 2:62] - med
    F = np.empty((n, 8), dtype=np.float64)
    F[:, 0] = np.abs(d1).mean(axis=1)
    F[:, 1] = np.abs(d1).max(axis=1)
    F[:, 2] = v.std(axis=1)
    F[:, 3] = np.abs(v - mean).max(axis=1)
    F[:, 4] = np.abs(resid).max(axis=1)
    F[:, 5] = np.abs(resid).mean(axis=1)
    F[:, 6] = (np.abs(d2) > 0.5).mean(axis=1)
    F[:, 7] = np.sqrt((d2 * d2).mean(axis=1))
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, D = F.shape
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    W = np.zeros((D, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = b1c * mW + (1 - b1c) * gW
        vW = b2c * vW + (1 - b2c) * gW * gW
        mb = b1c * mb + (1 - b1c) * gb
        vb = b2c * vb + (1 - b2c) * gb * gb
        W -= LR * (mW / (1 - b1c ** t)) / (np.sqrt(vW / (1 - b2c ** t)) + eps)
        b -= LR * (mb / (1 - b1c ** t)) / (np.sqrt(vb / (1 - b2c ** t)) + eps)
    out = struct.pack("<3i", MAGIC, D, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-robustfeat: ./infer weights.bin in.rec N
 * Recomputes the 8 robust temporal features (see train.py) in float64 and applies the
 * standardized linear classifier. Output: one byte per record, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 8
#define MAGNHdr 0x52465331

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

/* median of 5 doubles (middle of sorted); exact match to np.median for odd count */
static double med5(const double *w) {
    double s[5];
    memcpy(s, w, sizeof s);
    for (int i = 1; i < 5; i++) {
        double key = s[i]; int j = i - 1;
        while (j >= 0 && s[j] > key) { s[j + 1] = s[j]; j--; }
        s[j + 1] = key;
    }
    return s[2];
}

static void features(const unsigned char *x, int d, double *F) {
    double *v = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) v[i] = (double)x[i] / 255.0 * 8.0 - 4.0;
    /* first/second differences */
    double s1 = 0, m1 = 0, s2 = 0, cnt2 = 0, r2 = 0;
    for (int i = 1; i < d; i++) {
        double a = fabs(v[i] - v[i - 1]);
        s1 += a; if (a > m1) m1 = a;
    }
    for (int i = 2; i < d; i++) {
        double a = fabs((v[i] - v[i - 1]) - (v[i - 1] - v[i - 2]));
        s2 += a * a; if (a > 0.5) cnt2 += 1.0;
    }
    double mean = 0;
    for (int i = 0; i < d; i++) mean += v[i];
    mean /= d;
    double mdev = 0, var = 0;
    for (int i = 0; i < d; i++) {
        double e = v[i] - mean;
        double a = fabs(e);
        if (a > mdev) mdev = a;
        var += e * e;
    }
    var /= d;
    /* rolling median residual, i = 2 .. d-3 */
    double rmax = 0, rsum = 0; int rc = 0;
    for (int i = 2; i + 2 < d; i++) {
        double r = fabs(v[i] - med5(v + i - 2));
        if (r > rmax) rmax = r;
        rsum += r; rc++;
    }
    F[0] = s1 / (d - 1);
    F[1] = m1;
    F[2] = sqrt(var);
    F[3] = mdev;
    F[4] = rmax;
    F[5] = rc ? rsum / rc : 0.0;
    F[6] = cnt2 / (double)(d - 2);
    F[7] = sqrt(s2 / (double)(d - 2));
    free(v);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t mg, dc, cc;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&mg, wb, 4); memcpy(&dc, wb + 4, 4); memcpy(&cc, wb + 8, 4);
    size_t need = 12 + 8 * (size_t)(2 * dc + dc * cc + cc);
    if (mg != MAGNHdr || dc != D || cc < 1 || cc > 256 || nw != (long)need) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12);
    const double *sd = mu + dc;
    const double *W = sd + dc;
    const double *b = W + (long)dc * cc;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[D], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != dc) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, dc); return 3; }
        features(xi, dc, F);
        for (int c = 0; c < cc; c++) {
            double s = b[c];
            for (int j = 0; j < D; j++) s += (F[j] - mu[j]) / sd[j] * W[(long)j * cc + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < cc; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```