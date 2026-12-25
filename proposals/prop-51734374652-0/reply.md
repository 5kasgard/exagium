```hypothesis
Family: label-anofeat — a learned detector over engineered anomaly features, not raw bytes.
The three injected anomaly types (point spike, level shift, frequency change) are each captured by
cheap statistics of the de-quantized window: max/mean residual after a 5-tap moving average (spike),
difference of half-window means (level shift), zero-crossing rate and lag-1 autocorrelation of the
signal and its derivative (frequency change), plus global mean/std and max |diff|. A multinomial
logistic model on these standardized features, trained with balanced class weights, should model the
anomaly modes far more directly than label-linear's per-byte table (which must learn shape from raw
pixels) while costing ~10 feature passes per 64-byte item instead of a 64x256 table lookup.
A one-hidden-layer export is unnecessary if the features separate the classes; the linear head keeps
infer tiny and cheap.
Disconfirmation: if dev accuracy of label-anofeat is <= label-linear's dev accuracy, the engineered
features do not separate the anomaly modes better than the table family and the family should be
dropped. Training must stay deterministic (fixed seed, single thread) and finish in seconds.
```

```python
"""label-anofeat: multinomial logistic regression on engineered anomaly features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (bytes de-quantized to y = x*8/255 - 4, matching the card's (x+4)/8*255):
  0 mean(y)
  1 std(y)
  2 max |y - MA5(y)|          (point spike)
  3 mean |y - MA5(y)|
  4 mean(y[half2]) - mean(y[half1])   (level shift)
  5 zero-crossing rate of diff(y)     (frequency change)
  6 lag-1 autocorrelation of centered y
  7 max |diff(y)|
Weights file: int32 magic 0x414E4631, nf, C; float32 mu[nf], sd[nf], W[nf][C], b[C].
"""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-4, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xf = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = Xf.shape
    pad = 2
    cs = np.cumsum(np.pad(Xf, ((0, 0), (pad, pad)), mode="edge"), axis=1)
    ma = (cs[:, 4:] - cs[:, :-4]) / 5.0
    r = Xf - ma
    dif = np.diff(Xf, axis=1)
    yc = Xf - Xf.mean(axis=1, keepdims=True)
    f0 = Xf.mean(axis=1)
    f1 = Xf.std(axis=1)
    f2 = np.abs(r).max(axis=1)
    f3 = np.abs(r).mean(axis=1)
    f4 = Xf[:, d // 2:].mean(axis=1) - Xf[:, :d // 2].mean(axis=1)
    f5 = (dif[:, :-1] * dif[:, 1:] < 0).mean(axis=1)
    f6 = (yc[:, 1:] * yc[:, :-1]).mean(axis=1) / (yc.var(axis=1) + 1e-9)
    f7 = np.abs(dif).max(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    # balanced class weights
    cw = np.array([n / (C * max(1, (y == c).sum())) for c in range(C)])
    sw = cw[y]
    sw /= sw.mean()
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, 256):
            idx = order[s:s + 256]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None]
            P /= len(yy)
            gW = Z[idx].T @ P + L2 * W
            gb = P.sum(axis=0)
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, nf, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: logistic regression on engineered anomaly features.
 * ./infer weights.bin in.rec N
 * Weights file: int32 magic 0x414E4631, nf, C, unused; float32 mu[nf], sd[nf], W[nf][C], b[C].
 * Output: one byte per record, the argmax class (first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    int nf = hd[1], C = hd[2];
    if (nf < 1 || nf > MAXF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *bb = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 4) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double f[MAXF];
        double *yv = malloc(sizeof(double) * d);
        double *r = malloc(sizeof(double) * d);
        double *dv = malloc(sizeof(double) * (d - 1));
        double s = 0, s2 = 0;
        for (int j = 0; j < d; j++) {
            yv[j] = xi[j] * (8.0 / 255.0) - 4.0;
            s += yv[j]; s2 += yv[j] * yv[j];
        }
        double mean = s / d;
        double var = s2 / d - mean * mean;
        if (var < 0) var = 0;
        /* moving average, window 5, edge padding */
        double rmax = 0, rsum = 0;
        for (int j = 0; j < d; j++) {
            double cs = 0;
            for (int q = -2; q <= 2; q++) {
                int jj = j + q; if (jj < 0) jj = 0; if (jj > d - 1) jj = d - 1;
                cs += yv[jj];
            }
            r[j] = yv[j] - cs / 5.0;
            double a = fabs(r[j]);
            if (a > rmax) rmax = a;
            rsum += a;
        }
        double h1 = 0, h2 = 0;
        int half = d / 2;
        for (int j = 0; j < half; j++) h1 += yv[j];
        for (int j = half; j < d; j++) h2 += yv[j];
        h1 /= half; h2 /= (d - half);
        for (int j = 0; j < d - 1; j++) dv[j] = yv[j + 1] - yv[j];
        long zc = 0;
        for (int j = 0; j < d - 2; j++) if (dv[j] * dv[j + 1] < 0) zc++;
        double lag = 0;
        for (int j = 0; j + 1 < d; j++) lag += (yv[j] - mean) * (yv[j + 1] - mean);
        double dmax = 0;
        for (int j = 0; j < d - 1; j++) { double a = fabs(dv[j]); if (a > dmax) dmax = a; }
        f[0] = mean;
        f[1] = sqrt(var);
        f[2] = rmax;
        f[3] = rsum / d;
        f[4] = h2 - h1;
        f[5] = (double)zc / (d - 2);
        f[6] = lag / (var * (d - 1) + 1e-9);
        f[7] = dmax;
        free(yv); free(r); free(dv);
        double sc[256], bestv = 0;
        for (int c = 0; c < C; c++) {
            double z = bb[c];
            for (int j = 0; j < nf; j++)
                z += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            sc[c] = z;
            if (c == 0 || z > bestv) { bestv = z; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```