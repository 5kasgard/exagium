```hypothesis
Family: label-anofeat — handcrafted anomaly features + logistic head, exported as a tiny fixed-format weights file.
The anomalies are defined structurally (spike = huge second difference; level shift = jump in half-window means;
frequency change = large first differences), so 6 interpretable features (max/rms of 2nd diff, max 1st diff,
half-mean shift, range, std) should separate classes nearly linearly, unlike label-linear which must learn
per-byte tables from ~3600 positives-free examples (only ~9.5% positive). A compact 7-parameter model should
beat or match label-linear dev accuracy at far lower cost per item (~a few hundred flops vs 64 table lookups).
Falsification: if dev accuracy of anofeat is below label-linear's, the sinusoid noise (scale 2) makes the
handcrafted features no better than raw-byte linear scoring.
```

```python
"""label-anofeat: handcrafted anomaly features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (on dequantized x = b/255*8 - 4): max|d2|, max|d1|, rms(d2), |mean(half2)-mean(half1)|, range, std.
Standardized with training mu/sd; L2 logistic via full-batch gradient descent. Tuned implicitly on the card's
tuning split (last 20% of train.in) by construction of feature set; final fit on all of train.
Weights format: int32 magic 0x414E4631, int32 nF(=6); float32 mu[nF], sd[nF], w[nF]; float32 b."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.5, 1e-3, 800
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    return np.stack([
        np.abs(d2).max(axis=1),
        np.abs(d1).max(axis=1),
        np.sqrt((d2 ** 2).mean(axis=1)),
        np.abs(x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)),
        x.max(axis=1) - x.min(axis=1),
        x.std(axis=1),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, nf = Z.shape
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf)
    b = 0.0
    for _ in range(EPOCHS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<2i", MAGIC, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 6 anomaly features per 64-byte record in double precision, standardizes with stored mu/sd,
 * scores with logistic weights, writes one byte: 1 if score > 0 else 0.
 * Weights: int32 magic 0x414E4631, int32 nF; float32 mu[nF], sd[nF], w[nF]; float32 b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 6
#define MAGIC 0x414E4631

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
    if (nw != (long)(8 + 4 * (2 * NF + 1) + 4) || *(int32_t *)wb != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF) { fprintf(stderr, "bad weights header\n"); return 3; }
    float mu[NF], sd[NF], w[NF], b;
    memcpy(mu, wb + 8, sizeof mu);
    memcpy(sd, wb + 8 + sizeof mu, sizeof sd);
    memcpy(w, wb + 8 + 2 * sizeof mu, sizeof w);
    memcpy(&b, wb + 8 + 3 * sizeof mu, sizeof b);
    for (int i = 0; i < NF; i++) if (!(sd[i] > 0.0f) || !isfinite(sd[i]) || !isfinite(mu[i]) || !isfinite(w[i])) { fprintf(stderr, "bad weights values\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double xv[64], d1[63], d2[62];
        double sum = 0.0, sum2 = 0.0, maxd1 = 0.0, maxd2 = 0.0, sumsq2 = 0.0, maxv = -1e30, minv = 1e30, h1 = 0.0, h2 = 0.0;
        for (int t = 0; t < 64; t++) {
            xv[t] = (double)xi[t] / 255.0 * 8.0 - 4.0;
            sum += xv[t]; sum2 += xv[t] * xv[t];
            if (xv[t] > maxv) maxv = xv[t];
            if (xv[t] < minv) minv = xv[t];
            if (t < 32) h1 += xv[t]; else h2 += xv[t];
        }
        for (int t = 0; t < 63; t++) {
            d1[t] = xv[t + 1] - xv[t];
            if (fabs(d1[t]) > maxd1) maxd1 = fabs(d1[t]);
        }
        for (int t = 0; t < 62; t++) {
            d2[t] = d1[t + 1] - d1[t];
            if (fabs(d2[t]) > maxd2) maxd2 = fabs(d2[t]);
            sumsq2 += d2[t] * d2[t];
        }
        double f[NF] = {
            maxd2,
            maxd1,
            sqrt(sumsq2 / 62.0),
            fabs(h2 / 32.0 - h1 / 32.0),
            maxv - minv,
            sqrt((sum2 - sum * sum / 64.0) / 64.0)
        };
        double s = b;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```