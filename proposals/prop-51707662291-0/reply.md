```hypothesis
Family: label-fourier — a fixed feature extractor (signal-domain) + linear classifier for the anomaly task.
Anomaly windows here carry one of three injected effects: a spike (large one-step jump / broadband residual),
a level shift (mean of second half minus first half), or a frequency change (energy moves between low-frequency
DFT bins). So ~14 handcrafted features — mean, half-mean difference, max abs consecutive diff, diff std,
log DFT magnitudes at bins 1..8, and a low/high bin energy log-ratio — should separate classes far better than
256-way byte lookup tables that ignore temporal structure. Training is just standardized logistic regression
(Adam, fixed seed), fully deterministic. Failure mode: if the checker's dev accuracy for label-fourier is not
above label-linear (or equal with clearly lower ns/item), the features are missing the injected effects and
the family should be dropped.
```

```python
"""label-fourier: handcrafted signal features + standardized logistic regression for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-sample window (bytes -> values v = x/255*8 - 4):
  mean; mean(half2)-mean(half1); max|diff|; std of diff; log DFT magnitude bins 1..8; log energy ratio bins5-8/bins1-4; std.
Weights: int32 magic 0x31464546, nfeat, C (H=0), then float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 100
BINS = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0          # (n, d)
    n, d = V.shape
    t = np.arange(d)
    ang = 2.0 * math.pi * np.outer(t, np.arange(1, BINS + 1)) / d   # (d, B)
    cs, sn = np.cos(ang), np.sin(ang)
    m1 = V[:, :d // 2].mean(1)
    m2 = V[:, d // 2:].mean(1)
    df = np.diff(V, axis=1)
    a = (V @ cs) / d                                       # (n, B)
    b = (V @ sn) / d
    mag = np.sqrt(a * a + b * b) + 1e-12
    lo = np.sqrt((mag[:, :4] ** 2).sum(1)) + 1e-12
    hi = np.sqrt((mag[:, 4:] ** 2).sum(1)) + 1e-12
    F = np.column_stack([
        V.mean(1), m2 - m1, np.abs(df).max(1), df.std(1),
        np.log(mag), np.log(hi / lo), V.std(1),
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).astype(np.float64)
    mu, sd = F.mean(0), F.std(0); sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31464546, k, 0, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fourier: handcrafted signal features + linear classifier. ./infer weights.bin in.rec N
 * Each input record is d bytes (64). Output: one byte, argmax class (first max wins).
 * Weights: int32 magic 0x31464546, nfeat, 0, C; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BINS 8
#define NF ((4 + BINS + 2)) /* mean, halfdiff, maxdiff, diffstd, logmag[8], logratio, std */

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464546) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[3];
    if (nf != NF || C < 1 || C > 256 || hd[2] != 0 ||
        nw != 16 + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * NF);
    double *cs = malloc(sizeof(double) * 64 * BINS), *sn = malloc(sizeof(double) * 64 * BINS);
    for (int j = 0; j < 64; j++)
        for (int kk = 0; kk < BINS; kk++) {
            double a = 2.0 * M_PI * (double)j * (double)(kk + 1) / 64.0;
            cs[j * BINS + kk] = cos(a); sn[j * BINS + kk] = sin(a);
        }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], m1 = 0, m2 = 0, mx = 0, ds = 0, mean = 0, var = 0;
        for (int j = 0; j < 64; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
        mean /= 64.0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[32 + j]; }
        m1 /= 32.0; m2 /= 32.0;
        double dsum = 0, dsum2 = 0;
        for (int j = 0; j < 63; j++) {
            double d = v[j + 1] - v[j];
            if (fabs(d) > mx) mx = fabs(d);
            dsum += d; dsum2 += d * d;
        }
        ds = sqrt(dsum2 / 63.0 - (dsum / 63.0) * (dsum / 63.0));
        for (int kk = 0; kk < BINS; kk++) {
            double a = 0, bb = 0;
            for (int j = 0; j < 64; j++) { a += v[j] * cs[j * BINS + kk]; bb += v[j] * sn[j * BINS + kk]; }
            a /= 64.0; bb /= 64.0;
            z[4 + kk] = (float)(0.5 * log(a * a + bb * bb + 1e-12));
        }
        double lo = 0, hi = 0;
        for (int kk = 0; kk < 4; kk++) lo += exp(2.0 * z[4 + kk]);
        for (int kk = 4; kk < BINS; kk++) hi += exp(2.0 * z[4 + kk]);
        for (int j = 0; j < 64; j++) var += (v[j] - mean) * (v[j] - mean);
        z[0] = (float)mean; z[1] = (float)(m2 - m1); z[2] = (float)mx; z[3] = (float)ds;
        z[NF - 2] = (float)(0.5 * (log(hi + 1e-12) - log(lo + 1e-12)));
        z[NF - 1] = (float)sqrt(var / 64.0);
        double sc[256];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < NF; f++) s += (double)(((z[f] - mu[f]) / sd[f]) * W[(long)f * C + c]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```