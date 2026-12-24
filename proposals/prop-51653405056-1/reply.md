```hypothesis
Family: label-resid (residual-anomaly features + logistic head). Each window is decoded to floats, the dominant
sinusoid (k=1..4 by DFT amplitude) is subtracted, and a fixed vector of residual statistics is computed
(max|resid|, mean|resid|, resid RMS, half-window mean shift, lag-1 residual autocorrelation, mean|diff|,
mean, std). A logistic model over standardized features is trained in train.py and exported; infer.c recomputes
the same features in double precision and does argmax. This should beat raw-byte linear tables because the three
injection types (spike -> max|resid|, level shift -> half-window shift, frequency change -> residual
autocorrelation) map directly onto single features, giving a near-separable representation from ~10 dims instead
of learning it over 64*256 table entries. Cost per item is a few hundred ns of simple arithmetic. A result showing
failure: dev accuracy no better than label-linear (within ~0.5%), meaning the injected anomalies are not captured
by these residual statistics.
```

```python
"""label-resid: residual-sinusoid anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window: decode v=x/255*8-4; fit and remove the dominant sinusoid (DFT k=1..4);
then [max|r|, mean|r|, rms(r), mean(r[:32])-mean(r[32:]), lag1 autocorr of r, mean|diff(v)|, mean(v), std(v)].
Standardized, then softmax logistic trained with Adam. Weights: int32 magic 0x414E4631, nf, C; float32
mu[nf], sd[nf], W[nf][C], b[C]. Feature code is mirrored exactly in infer.c (double precision)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 400000, 200
TWO_PI = 2.0 * math.pi


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v):
    n = len(v)
    best_r, best_p = None, -1.0
    for k in (1, 2, 3, 4):
        a = 0.0
        b = 0.0
        for i in range(n):
            ph = TWO_PI * k * i / n
            a += v[i] * math.sin(ph)
            b += v[i] * math.cos(ph)
        a *= 2.0 / n
        b *= 2.0 / n
        p = a * a + b * b
        if p > best_p:
            best_p = p
            best_r = [v[i] - a * math.sin(TWO_PI * k * i / n) - b * math.cos(TWO_PI * k * i / n) for i in range(n)]
    r = best_r
    m = sum(r) / n
    maxr = max(abs(x) for x in r)
    meanar = sum(abs(x) for x in r) / n
    rms = math.sqrt(sum(x * x for x in r) / n)
    h1 = sum(r[: n // 2]) / (n // 2)
    h2 = sum(r[n // 2:]) / (n - n // 2)
    var = sum((x - m) ** 2 for x in r) / n
    if var > 0:
        num = sum((r[i] - m) * (r[i + 1] - m) for i in range(n - 1)) / (n - 1)
        lag1 = num / var
    else:
        lag1 = 0.0
    mv = sum(v) / n
    md = sum(abs(v[i + 1] - v[i]) for i in range(n - 1)) / (n - 1)
    sv = math.sqrt(sum((x - mv) ** 2 for x in v) / n)
    return [maxr, meanar, rms, h1 - h2, lag1, md, mv, sv]


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    keys = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    y = np.array([r[0] for r in keys], dtype=np.int64)
    X = np.array([features([b / 255.0 * 8.0 - 4.0 for b in r[:d]]) for r in recs], dtype=np.float64)
    n, nf = X.shape
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, nf, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes residual-sinusoid anomaly features (mirrors train.py exactly, double precision), standardizes
 * with stored mu/sd, scores a linear softmax head, outputs the argmax class byte. Weights: int32 magic
 * 0x414E4631, nf, C, d; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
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

#define MAXF 16

static void features(const unsigned char *xb, int d, double *f) {
    double v[4096], r[4096];
    if (d > 4096) { fprintf(stderr, "record too long\n"); exit(3); }
    for (int i = 0; i < d; i++) v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    double best_p = -1.0, ba = 0.0, bb = 0.0, bk = 1.0;
    for (int k = 1; k <= 4; k++) {
        double a = 0.0, b = 0.0;
        for (int i = 0; i < d; i++) {
            double ph = 2.0 * M_PI * k * i / d;
            a += v[i] * sin(ph);
            b += v[i] * cos(ph);
        }
        a *= 2.0 / d; b *= 2.0 / d;
        double p = a * a + b * b;
        if (p > best_p) { best_p = p; ba = a; bb = b; bk = k; }
    }
    for (int i = 0; i < d; i++) {
        double ph = 2.0 * M_PI * bk * i / d;
        r[i] = v[i] - ba * sin(ph) - bb * cos(ph);
    }
    double m = 0.0;
    for (int i = 0; i < d; i++) m += r[i];
    m /= d;
    double maxr = 0.0, meanar = 0.0, ms = 0.0;
    for (int i = 0; i < d; i++) {
        double a = fabs(r[i]);
        if (a > maxr) maxr = a;
        meanar += a;
        ms += r[i] * r[i];
    }
    meanar /= d; ms /= d;
    int h = d / 2;
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < h; i++) h1 += r[i];
    for (int i = h; i < d; i++) h2 += r[i];
    h1 /= h; h2 /= (d - h);
    double var = 0.0, num = 0.0;
    for (int i = 0; i < d; i++) var += (r[i] - m) * (r[i] - m);
    var /= d;
    if (var > 0) {
        for (int i = 0; i < d - 1; i++) num += (r[i] - m) * (r[i + 1] - m);
        num /= (d - 1);
        num /= var;
    } else num = 0.0;
    double mv = 0.0, md = 0.0;
    for (int i = 0; i < d; i++) mv += v[i];
    mv /= d;
    for (int i = 0; i < d - 1; i++) md += fabs(v[i + 1] - v[i]);
    md /= (d - 1);
    double sv = 0.0;
    for (int i = 0; i < d; i++) sv += (v[i] - mv) * (v[i] - mv);
    sv = sqrt(sv / d);
    f[0] = maxr; f[1] = meanar; f[2] = sqrt(ms); f[3] = h1 - h2;
    f[4] = num; f[5] = md; f[6] = mv; f[7] = sv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 32 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2], d = hd[3];
    if (nf < 1 || nf > MAXF || C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], z[MAXF], s[256];
    unsigned char ob = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int j = 0; j < nf; j++) {
            double sdd = sd[j] > 1e-9f ? sd[j] : 1e-9f;
            z[j] = (f[j] - (double)mu[j]) / sdd;
        }
        for (int c = 0; c < C; c++) {
            double sc = (double)b[c];
            for (int j = 0; j < nf; j++) sc += z[j] * (double)W[(long)j * C + c];
            s[c] = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        ob = best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```