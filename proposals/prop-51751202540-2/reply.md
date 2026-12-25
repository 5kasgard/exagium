```hypothesis
Family: label-sigfeat — a hand-crafted anomaly-statistics detector with a trained logistic head.
Each 64-byte window is reduced to 4 interpretable scalar features computed in the sample domain:
(1) max |second difference| / sd (spike detector), (2) max |x - mean| / sd (outlier),
(3) |mean(second half) - mean(first half)| / sd (level shift), (4) second-difference energy / total
energy (frequency change). A logistic regression on z-scored features is fit by deterministic full-batch
Adam. The three injected anomaly types (±8sd spike, +6sd shift, frequency change) each map onto exactly
one dominant feature, so a linear head on these stats should beat a 64-way raw-byte linear model
(label-linear) which must learn the statistics itself from 4000 examples. If dev accuracy does not beat
label-linear (i.e. the features miss a anomaly type or noise swamps them), the hypothesis fails.
```

```python
"""label-sigfeat: hand-crafted anomaly statistics + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, numpy only)
weights.bin: int32 magic 0x53464731, int32 F, then float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 0, 4000, 0.05, 1e-3
MAGIC = 0x53464731


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    mean = X.mean(axis=1, keepdims=True)
    xc = X - mean
    sd = np.sqrt((xc * xc).mean(axis=1)) + 1e-9
    d2 = np.diff(X, 2, axis=1)
    f_spike = np.abs(d2).max(axis=1) / (2.0 * sd)
    f_out = np.abs(xc).max(axis=1) / sd
    mid = d // 2
    f_shift = np.abs(X[:, mid:].mean(axis=1) - X[:, :mid].mean(axis=1)) / sd
    f_hf = (d2 * d2).sum(axis=1) / ((xc * xc).sum(axis=1) + 1e-9)
    return np.stack([f_spike, f_out, f_shift, f_hf], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sg = F.mean(axis=0), F.std(axis=0) + 1e-9
    Z = (F - mu) / sg
    n = Z.shape[0]
    Y = np.stack([1.0 - y, y], axis=1)  # one-hot, class 1 = anomaly
    w = np.zeros(2, dtype=np.float64)
    W = np.zeros((F.shape[1], 2), dtype=np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mw = np.zeros_like(w); vw = np.zeros_like(w)
    rng = np.random.default_rng(SEED)
    del rng
    for t in range(1, STEPS + 1):
        s = Z @ W + w
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gw = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
    # fold class-0 weights into class-1 (softmax argmax == sign of delta)
    wd = W[:, 1] - W[:, 0]
    bd = w[1] - w[0]
    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += wd.astype("<f4").tobytes() + np.array([bd], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * weights: int32 magic 0x53464731, int32 F, float32 mu[F], sd[F], w[F], b.
 * For each record compute the same features as train.py, score, output class byte. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x53464731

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != MAGIC) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (F != 4 || nw != 8 + 16L * F + 4L) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sg = mu + F, *w = sg + F;
    float b = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 4) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) mean += xi[j];
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) { double v = xi[j] - mean; var += v * v; }
        var /= d;
        double sd = sqrt(var) + 1e-9;
        double d2max = 0.0, xmax = 0.0, d2e = 0.0;
        for (int j = 1; j + 1 < d; j++) {
            double s = fabs(2.0 * xi[j] - xi[j - 1] - xi[j + 1]);
            if (s > d2max) d2max = s;
        }
        for (int j = 0; j < d; j++) {
            double v = fabs(xi[j] - mean);
            if (v > xmax) xmax = v;
        }
        for (int j = 1; j + 1 < d; j++) {
            double s = 2.0 * xi[j] - xi[j - 1] - xi[j + 1];
            d2e += s * s;
        }
        int mid = d / 2;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < mid; j++) m1 += xi[j];
        for (int j = mid; j < d; j++) m2 += xi[j];
        m1 /= mid; m2 /= (d - mid);
        double f[4] = { d2max / (2.0 * sd), xmax / sd, fabs(m2 - m1) / sd,
                        d2e / (var * d + 1e-9) };
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * ((f[j] - (double)mu[j]) / (double)sg[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```