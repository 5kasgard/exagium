```hypothesis
Family: label-specres — a hand-crafted signal-feature classifier for the anomaly task. Instead of
learning per-byte tables, it decodes each 64-byte window to a signal and extracts deterministic
features: mean, std, |DFT| magnitudes for k=1..10 (frequency change moves energy between bins),
max |first difference| and max |second difference| (spikes), and max deviation from a 5-sample
moving average (spikes/level shifts). A small L2 logistic regression on the standardized features
is trained with deterministic full-batch Adam in numpy; infer.c recomputes the same features in C
and applies the linear model. Why it should win: the anomalies are defined by spectral and
discontinuity structure that 10 informative features capture directly, while label-linear must
learn 64x256 table entries from 4000 noisy examples. Failure mode: if the sinusoid phase/amplitude
variation across normal windows makes the spectral features no more discriminative than raw bytes,
dev accuracy will fall to the majority floor (~0.895) or below label-linear — that outcome rejects
the family.
```

```python
"""label-specres: hand-crafted spectral + residual features + L2 logistic regression for the
anomaly task (64-byte windows of noisy sinusoids, 10% with spike / level shift / frequency change).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (double): mean, std, |DFT| magnitudes k=1..10 (normalized by 32), max|d1|, max|d2|,
max|x - moving_average(5)|. Standardized on train; full-batch Adam, 4000 steps, lr 0.05, L2 1e-3.
Weights format: int32 magic 0x53454331, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3
NFREQ = 10
MAGIC = 0x53454331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n, 64) uint8 -> (n, F) float64 features (same math as infer.c)."""
    x = (X.astype(np.float64) - 127.5) / 31.875
    n, d = x.shape
    j = np.arange(d, dtype=np.float64)
    cols = [x.mean(axis=1), x.std(axis=1)]
    for k in range(1, NFREQ + 1):
        c = np.cos(2.0 * np.pi * k * j / d)
        s = np.sin(2.0 * np.pi * k * j / d)
        cols.append(np.hypot(x @ c, x @ s) / (d / 2.0))
    d1 = np.abs(np.diff(x, axis=1)).max(axis=1)
    d2 = np.abs(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]).max(axis=1)
    cs = np.cumsum(np.pad(x, ((0, 0), (2, 2)), mode="edge"), axis=1)
    ma = (cs[:, 4:] - cs[:, :-4]) / 5.0
    mr = np.abs(x - ma).max(axis=1)
    cols.extend([d1, d2, mr])
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n, f = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((n, 1))], axis=1)  # bias column
    rng = np.random.default_rng(SEED)
    W = np.zeros((f + 1, C), dtype=np.float64)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    for t in range(1, STEPS + 1):
        S = Z @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        grad = Z.T @ G
        grad[:-1] += L2 * W[:-1]
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        W -= LR * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
    Wb = np.ascontiguousarray(W.T).astype("<f4")  # [C][F+1]: rows = per-class weights + bias
    out = struct.pack("<3i", MAGIC, f, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + Wb.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specres: ./infer weights.bin in.rec N
 * Recomputes the spectral/residual features of each 64-byte window (same math as train.py),
 * standardizes with stored mu/sd, and outputs the argmax class (first max wins).
 * Weights: int32 magic 0x53454331, F, C; float32 mu[F], sd[F], W[C][F+1] (last col = bias). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NFREQ 10
#define MAGIC 0x53454331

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

static double ctab[NFREQ][D], stab[NFREQ][D];

static void build_tables(void) {
    for (int k = 1; k <= NFREQ; k++)
        for (int j = 0; j < D; j++) {
            ctab[k - 1][j] = cos(2.0 * M_PI * k * j / D);
            stab[k - 1][j] = sin(2.0 * M_PI * k * j / D);
        }
}

static void features(const unsigned char *xb, int F, double *out) {
    double x[D], sum = 0.0, sq = 0.0;
    for (int j = 0; j < D; j++) {
        x[j] = ((double)xb[j] - 127.5) / 31.875;
        sum += x[j]; sq += x[j] * x[j];
    }
    double mean = sum / D;
    double var = sq / D - mean * mean;
    if (var < 0.0) var = 0.0;
    double sd = sqrt(var);
    int fi = 0;
    out[fi++] = mean;
    out[fi++] = sd;
    for (int k = 0; k < NFREQ; k++) {
        double cr = 0.0, ci = 0.0;
        for (int j = 0; j < D; j++) { cr += x[j] * ctab[k][j]; ci += x[j] * stab[k][j]; }
        out[fi++] = sqrt(cr * cr + ci * ci) / (D / 2.0);
    }
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j + 1 < D; j++) { double a = fabs(x[j + 1] - x[j]); if (a > m1) m1 = a; }
    for (int j = 0; j + 2 < D; j++) {
        double a = fabs(x[j + 2] - 2.0 * x[j + 1] + x[j]);
        if (a > m2) m2 = a;
    }
    double mr = 0.0;
    for (int j = 0; j < D; j++) {
        double s = 0.0;
        for (int t = -2; t <= 2; t++) {
            int jj = j + t; if (jj < 0) jj = 0; if (jj >= D) jj = D - 1;
            s += x[jj];
        }
        double a = fabs(x[j] - s / 5.0);
        if (a > mr) mr = a;
    }
    out[fi++] = m1; out[fi++] = m2; out[fi++] = mr;
    (void)F;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F != NFREQ + 3 || C != 2 || nw != 12L + 4L * (2L * F + (long)C * (F + 1))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *W = sd + F;
    build_tables();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[NFREQ + 3], sc[2];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F, ft);
        for (int c = 0; c < C; c++) {
            double s = W[(long)c * (F + 1) + F]; /* bias */
            for (int f = 0; f < F; f++) {
                double z = (ft[f] - mu[f]) / (sd[f] < 1e-12f ? 1e-12f : sd[f]);
                s += z * W[(long)c * (F + 1) + f];
            }
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```