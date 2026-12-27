```hypothesis
Family: residual-feature anomaly detector (label-anomaly). Instead of learning byte tables end-to-end, decode each window to signal values, take out a robust per-window baseline (median), and score six handcrafted features: max/mean residual, max second difference, half-to-half mean shift (level shift), half-to-half local-variation change (frequency change), and max first difference (spike). A small deterministic logistic regression on these features is trained on train.in/train.key. Sinusoid normals have smooth, low-median residuals, while all three injected anomaly types (spike, +6sd level shift, frequency change) produce large values in at least one of these features, so a linear separator on them should beat a 64-byte linear model trained from raw bytes. If dev accuracy does not exceed label-linear (or cost per item is not clearly lower), the hypothesis fails: the anomaly signatures are not separable by these residual statistics.
```

```python
"""Residual-feature anomaly detector for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread)
Features per window (bytes decoded as v = x/255*8 - 4): max |v - median|, rms residual,
max |second difference|, |mean(second half) - mean(first half)|, ||d1|(2nd half)-|(1st half)||,
max |first difference|. Standardized, then logistic regression by fixed-step full-batch GD.
weights.bin: int32 magic 0x31464E41, int32 NF, float32 mean[NF], sd[NF], w[NF], b."""
import json, struct, sys

import numpy as np

NF = 6
STEPS, LR, L2 = 4000, 0.5, 1e-3
MAGIC = 0x31464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    med = np.median(v, axis=1, keepdims=True)
    r = v - med
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    h = v.shape[1] // 2
    f1 = np.abs(r).max(axis=1)
    f2 = np.sqrt((r * r).mean(axis=1))
    f3 = np.abs(d2).max(axis=1)
    f4 = np.abs(v[:, h:].mean(axis=1) - v[:, :h].mean(axis=1))
    f5 = np.abs(np.abs(d1[:, h - 1:]).mean(axis=1) - np.abs(d1[:, :h]).mean(axis=1))
    f6 = np.abs(d1).max(axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    n = len(y)
    for _ in range(STEPS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = (Z.T @ g) / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<ii", MAGIC, NF)
    out += np.concatenate([mu, sd, w, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-feature anomaly detector: ./infer weights.bin in.rec N
 * weights.bin: int32 magic, int32 NF, float32 mean[NF], sd[NF], w[NF], b.
 * Each input record is d bytes; output is one byte: 1 if score > 0 else 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > 256 || nw != 8L + 4L * (3L * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    float bias;
    memcpy(&bias, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v[MAXD], r[MAXD], buf[MAXD];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 3 || (long)k > MAXD) { fprintf(stderr, "bad item %ld len %u\n", i, k); return 3; }
        int d = (int)k, h = d / 2;
        double s1 = 0, s2 = 0;
        for (int j = 0; j < d; j++) {
            v[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
            buf[j] = v[j];
            if (j < h) s1 += v[j]; else s2 += v[j];
        }
        qsort(buf, d, sizeof(float), cmpf);
        float med = d % 2 ? buf[d / 2] : 0.5f * (buf[d / 2 - 1] + buf[d / 2]);
        float f1 = 0, f2 = 0, f3 = 0, f6 = 0;
        double m1 = 0, m2 = 0;
        for (int j = 0; j < d; j++) {
            float a = v[j] - med; if (a < 0) a = -a;
            r[j] = a; f1 = a > f1 ? a : f1; f2 += a * a;
        }
        f2 = (float)sqrt(f2 / d);
        for (int j = 1; j + 1 < d; j++) {
            float a = v[j + 1] - 2 * v[j] + v[j - 1]; if (a < 0) a = -a;
            f3 = a > f3 ? a : f3;
        }
        float f4 = (float)fabs(s2 / (d - h) - s1 / h);
        for (int j = 0; j + 1 < d; j++) {
            float a = v[j + 1] - v[j]; if (a < 0) a = -a;
            f6 = a > f6 ? a : f6;
            if (j + 1 < h) m1 += a; else if (j >= h - 1) m2 += a;
        }
        float f5 = (float)fabs(m2 / (d - h) - m1 / (h - 1 > 0 ? h - 1 : 1));
        float F[6] = {f1, f2, f3, f4, f5, f6};
        float sc = bias;
        for (int j = 0; j < nf && j < 6; j++) sc += w[j] * (F[j] - mu[j]) / (sd[j] != 0 ? sd[j] : 1.0f);
        unsigned char out = sc > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```