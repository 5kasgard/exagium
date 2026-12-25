```hypothesis
Family: label-feat-logreg — a 12-dimensional hand-crafted temporal/spectral feature extractor (mean, std, max/min, second-difference spike score, CUSUM level-shift score, half-window DFT magnitude distance and dominant-bin shift for the frequency-change anomaly, mean/max first difference, half-window spectral energy ratio, and a count of extreme samples) fed into a plain multinomial logistic regression trained full-batch with Adam (no RNG at all, so determinism is trivial).

Why it should beat label-linear: the injected anomalies are defined by local temporal shape (a spike relative to neighbours, a step between halves, a spectral change between halves). A per-byte lookup table is permutation-invariant over positions paired with fixed columns and must learn these relational patterns from 4000 noisy examples; the features compute them directly and near-noiselessly, so a linear model on top should separate the classes far better with 12 parameters.

Failure mode: if the dev accuracy of this family is not clearly above label-linear's (or does not at least match it at much lower per-item cost), the hand-crafted features are not capturing the injected anomaly types and the family should be dropped. Majority floor is ~0.895.
```

```python
"""label-feat-logreg: hand-crafted temporal/spectral features + multinomial logistic regression
for fixed-size byte label tasks (here: 64-sample anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG used)
Features (float64, computed identically in infer.c):
 f0 mean, f1 std, f2 max, f3 min (x = b*8/255 - 4)
 f4 max_i |x[i] - (x[i-1]+x[i+1])/2|            (spike)
 f5 max_k |mean(x[:k]) - mean(x[k:])|, k=1..63  (level shift)
 f6 max_k |A1_k - A2_k|, A = |DFT bin k|/32, k=1..8, halves  (frequency change)
 f7 |argmax_k A1_k - argmax_k A2_k|
 f8 mean|diff(x)|, f9 max|diff(x)|
 f10 log((sum A2^2+eps)/(sum A1^2+eps))
 f11 count(|x| > 2.5)
Weights: int32 magic 0x41465231, F, C, d; float32 mu[F], sd[F], W[F][C], b[C].
A post-training bias shift sets the class-1 threshold to the train positive rate."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x41465231
BINS = 8
F = 12
D = 64
LR, L2, STEPS = 0.05, 1e-4, 4000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    x = B.astype(np.float64) * (8.0 / 255.0) - 4.0
    d = np.diff(x)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    ks = np.arange(1, D)
    m1 = cs[ks] / ks
    m2 = (cs[D] - cs[ks]) / (D - ks)
    ang = -2.0 * math.pi * np.outer(np.arange(1, BINS + 1), np.arange(32)) / 32.0
    co, si = np.cos(ang), np.sin(ang)
    A1 = np.hypot(co @ x[:32], si @ x[:32]) / 32.0
    A2 = np.hypot(co @ x[32:], si @ x[32:]) / 32.0
    f = np.empty(F)
    f[0] = x.mean()
    f[1] = x.std()
    f[2] = x.max()
    f[3] = x.min()
    f[4] = np.abs(x[1:-1] - 0.5 * (x[:-2] + x[2:])).max()
    f[5] = np.abs(m1 - m2).max()
    f[6] = np.abs(A1 - A2).max()
    f[7] = abs(int(np.argmax(A1)) - int(np.argmax(A2)))
    f[8] = np.abs(d).mean()
    f[9] = np.abs(d).max()
    f[10] = math.log((float(np.sum(A2 * A2)) + 1e-9) / (float(np.sum(A1 * A1)) + 1e-9))
    f[11] = float((np.abs(x) > 2.5).sum())
    return f


def main():
    card = json.load(open(sys.argv[1]))
    rows = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = int(card["classes"])
    n = len(rows)
    X = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(n, card["input"]["bytes"])
    Feat = np.stack([features(X[i]) for i in range(n)])
    mu = Feat.mean(axis=0)
    sd = np.maximum(Feat.std(axis=0), 1e-6)
    Z = ((Feat - mu) / sd).astype(np.float64)
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    r = float(y.mean())
    if 0.0 < r < 1.0:
        b[1] += math.log((1.0 - r) / r)
    out = struct.pack("<4i", MAGIC, F, C, D)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-logreg inference: ./infer weights.bin in.rec N
 * Features computed in double, identical formulas to train.py (see its docstring).
 * Weights: int32 magic 0x41465231, F, C, d; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BINS 8
#define NF 12
#define D 64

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

static double CO[BINS][32], SI[BINS][32];

static void init_tables(void) {
    for (int k = 0; k < BINS; k++)
        for (int i = 0; i < 32; i++) {
            double a = -2.0 * M_PI * (k + 1) * i / 32.0;
            CO[k][i] = cos(a); SI[k][i] = sin(a);
        }
}

static void dft_mags(const double *x, double *A) {
    for (int k = 0; k < BINS; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < 32; i++) { re += CO[k][i] * x[i]; im += SI[k][i] * x[i]; }
        A[k] = sqrt(re * re + im * im) / 32.0;
    }
}

static void features(const unsigned char *B, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = B[i] * (8.0 / 255.0) - 4.0;
    double sum = 0.0, sq = 0.0, mx = x[0], mn = x[0], cs[D + 1];
    cs[0] = 0.0;
    for (int i = 0; i < D; i++) {
        sum += x[i]; cs[i + 1] = sum;
        if (x[i] > mx) mx = x[i];
        if (x[i] < mn) mn = x[i];
    }
    double mean = sum / D;
    for (int i = 0; i < D; i++) { double e = x[i] - mean; sq += e * e; }
    f[0] = mean; f[1] = sqrt(sq / D); f[2] = mx; f[3] = mn;
    double spike = 0.0;
    for (int i = 1; i < D - 1; i++) {
        double v = fabs(x[i] - 0.5 * (x[i - 1] + x[i + 1]));
        if (v > spike) spike = v;
    }
    f[4] = spike;
    double lev = 0.0;
    for (int k = 1; k < D; k++) {
        double v = fabs(cs[k] / k - (cs[D] - cs[k]) / (D - k));
        if (v > lev) lev = v;
    }
    f[5] = lev;
    double A1[BINS], A2[BINS];
    dft_mags(x, A1); dft_mags(x + 32, A2);
    double md = 0.0; int a1 = 0, a2 = 0, am = 0;
    for (int k = 0; k < BINS; k++) {
        double v = fabs(A1[k] - A2[k]);
        if (v > md) md = v;
        if (A1[k] > A1[a1]) a1 = k;
        if (A2[k] > A2[a2]) a2 = k;
        am += (k + 1) * (k + 1);
    }
    (void)am;
    f[6] = md;
    f[7] = a1 > a2 ? a1 - a2 : a2 - a1;
    double ad = 0.0, asq = 0.0;
    for (int i = 0; i < D - 1; i++) { double v = fabs(x[i + 1] - x[i]); ad += v; if (v > asq) asq = v; }
    f[8] = ad / (D - 1); f[9] = asq;
    double s1 = 0.0, s2 = 0.0;
    for (int k = 0; k < BINS; k++) { s1 += A1[k] * A1[k]; s2 += A2[k] * A2[k]; }
    f[10] = log((s2 + 1e-9) / (s1 + 1e-9));
    int cnt = 0;
    for (int i = 0; i < D; i++) if (fabs(x[i]) > 2.5) cnt++;
    f[11] = (double)cnt;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    init_tables();
    float *wf = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; memcpy(&magic, wf, 4);
    int32_t Fv, Cv, dv;
    memcpy(&Fv, wf + 1, 4); memcpy(&Cv, wf + 2, 4); memcpy(&dv, wf + 3, 4);
    if (magic != 0x41465231 || Fv != NF || Cv < 1 || Cv > 256 || dv != D) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw != 16 + 4L * (3 * NF + (long)NF * Cv + Cv)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = wf + 4, *sd = mu + NF, *W = sd + NF, *b = W + (long)NF * Cv;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[256];
    unsigned char best = 0, out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *ri = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(ri, f);
        for (int c = 0; c < Cv; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++)
                s += (double)W[(long)j * Cv + c] * ((f[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < Cv; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        out[0] = best;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```