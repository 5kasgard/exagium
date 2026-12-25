```hypothesis
Family: label-anofeat — a fixed, hand-designed anomaly feature extractor (level-shift means, max/mean first and second differences, zero-crossing rates overall and per half, moving-average residual peak, overall std) followed by a multinomial logistic head trained with Adam on the card's training records.
Why it should do well: the three anomaly types in the card are exactly what these features separate — a single ±8 sd spike dominates the second difference, a +6 sd level shift makes half-window means differ hugely, and a frequency change moves the zero-crossing rate. A linear head on ~9 near-separating features should classify most anomalies confidently while staying with the majority on clean windows, beating label-linear which must learn per-byte tables from only 4000 examples.
What would show it does not: if dev accuracy is at or below the majority baseline (~89.5%) or below label-linear, the features are not capturing the injected anomaly types (e.g. quantization noise swamps the signals) and the family should be dropped.
```

```python
"""label-anofeat: fixed anomaly features + logistic head for 64-sample ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (double precision, v = b*8/255 - 4):
 0 mean(v[last d/4]) - mean(v[first d/4])          (level shift)
 1 max |second difference|                          (spike)
 2 mean |first difference|                          (roughness)
 3 zero crossings of v - mean(v)                    (frequency)
 4 |zero crossings first half - second half|
 5 std(v)
 6 max |v - centered 5-tap moving average|          (spike vs smooth)
 7 max |first difference|
 8 mean(v[last d/8]) - mean(v[first d/8])
Standardized by train mean/sd; softmax regression, Adam lr 5e-2, L2 1e-4, batch 64.
Weights: int32 magic 0x414E4631, F, C, d; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 5e-2, 1e-4, 64, 800000, 300
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X)
    n, d = X.shape
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.empty((n, d - 1)); d2 = np.empty((n, d - 2))
    d1 = v[:, 1:] - v[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    m = v.mean(axis=1)
    s = v - m[:, None]
    sb = np.signbit(s)
    zc = np.diff(sb, axis=1).sum(axis=1).astype(np.float64)
    z1 = np.diff(sb[:, :d // 2], axis=1).sum(axis=1).astype(np.float64)
    z2 = np.diff(sb[:, d - d // 2:], axis=1).sum(axis=1).astype(np.float64)
    # centered 5-tap moving average with shrinking edges
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)
    ma = np.empty((n, d))
    for i in range(d):
        lo, hi = max(0, i - 2), min(d - 1, i + 2)
        ma[:, i] = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)
    res = np.abs(v - ma).max(axis=1)
    F = np.stack([
        v[:, d - d // 4:].mean(1) - v[:, :d // 4].mean(1),
        np.abs(d2).max(1),
        np.abs(d1).mean(1),
        zc,
        np.abs(z1 - z2),
        v.std(1),
        res,
        np.abs(d1).max(1),
        v[:, d - d // 8:].mean(1) - v[:, :d // 8].mean(1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = F.shape[0]
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F.shape[1], C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P / len(yy)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    nf = F.shape[1]
    out = struct.pack("<4i", MAGIC, nf, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x414E4631, F, C, d; then mu[F], sd[F], W[F][C], b[C] as float32),
 * computes the same 9 anomaly features per record in double precision, argmax class. */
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

#define MAXF 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || d < 8 ||
        nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= d;
        int q = d / 4, e = d / 8;
        double m1 = 0, m2 = 0, m3 = 0, m4 = 0;
        for (int j = 0; j < q; j++) m1 += v[j];
        for (int j = d - q; j < d; j++) m2 += v[j];
        for (int j = 0; j < e; j++) m3 += v[j];
        for (int j = d - e; j < d; j++) m4 += v[j];
        m1 /= q; m2 /= q; m3 /= e; m4 /= e;
        double f0 = m2 - m1;
        double d1prev = v[1] - v[0];
        double f1 = 0, f2 = 0, f7 = 0, f6sq = 0;
        if (fabs(d1prev) > f7) f7 = fabs(d1prev);
        for (int j = 1; j < d; j++) {
            double a = v[j] - v[j - 1];
            f2 += fabs(a); f6sq += (v[j - 1] - mean) * (v[j - 1] - mean);
            if (fabs(a) > f7) f7 = fabs(a);
            if (j >= 2) {
                double b2 = a - d1prev; d1prev = a;
                if (fabs(b2) > f1) f1 = fabs(b2);
            }
        }
        f2 /= d - 1; f6sq += (v[d - 1] - mean) * (v[d - 1] - mean);
        double f6 = sqrt(f6sq / d);
        int prev = (v[0] - mean) < 0, zc = 0, z1 = 0, z2 = 0;
        for (int j = 1; j < d; j++) {
            int cur = (v[j] - mean) < 0;
            if (cur != prev) {
                zc++;
                if (j < d / 2) z1++; else z2++;
            }
            prev = cur;
        }
        double f3 = zc, f4 = z1 > z2 ? z1 - z2 : z2 - z1;
        double f5 = 0;
        for (int j = 0; j < d; j++) {
            int lo = j >= 2 ? j - 2 : 0, hi = j <= d - 3 ? j + 2 : d - 1;
            double ma = 0;
            for (int t2 = lo; t2 <= hi; t2++) ma += v[t2];
            ma /= hi - lo + 1;
            double r = fabs(v[j] - ma);
            if (r > f5) f5 = r;
        }
        double feat[MAXF]; int nf = 0;
        feat[nf++] = f0; feat[nf++] = f1; feat[nf++] = f2; feat[nf++] = f3;
        feat[nf++] = f4; feat[nf++] = f6; feat[nf++] = f5; feat[nf++] = f7;
        feat[nf++] = m4 - m3;
        if (nf != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double sc[256], best;
        int bestc = 0;
        for (int c = 0; c < C; c++) {
            double s = bb[c];
            for (int j = 0; j < F; j++)
                s += W[(long)j * C + c] * ((feat[j] - mu[j]) / (sd[j] != 0 ? sd[j] : 1.0f));
            sc[c] = s;
            if (c == 0 || s > best) { best = s; bestc = c; }
        }
        (void)sc;
        unsigned char out = (unsigned char)bestc;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```