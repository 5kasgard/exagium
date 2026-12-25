```hypothesis
Family: label-featlin — handcrafted time-series residual features + a linear softmax classifier (not in the existing family list).

Why: the three anomaly types (spike, level shift, frequency change) are temporal-structure patterns, not per-byte value patterns, so the per-byte table of label-linear is a weak basis. Features that expose them directly should separate classes with a simple linear boundary: z-scored samples (level shift moves the whole window), first/second differences (spikes and frequency changes show as large d2 / characteristic d1 runs), plus max|z|, max|d1|, max|d2| (spike magnitude, non-linear cues). 192 double-precision features, logistic regression with class-balanced cross-entropy (10% positives) trained by Adam; weights are just a D×C matrix, so inference is one dot product per item — cheaper per item than the 64×W table sum and likely more accurate.

Falsification: if dev accuracy of label-featlin does not exceed label-linear (and does not at least match it at lower ns/item), the temporal features do not capture the injected anomaly types better than raw per-byte tables and the family should be dropped.
```

```python
"""label-featlin: handcrafted time-domain residual features + linear softmax for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window of d bytes (d>=3), computed in float64: z-scored samples (d), first differences (d-1),
second differences (d-2), and max|z|, max|d1|, max|d2| (3). D = 3*d. Weighted cross-entropy (balanced classes),
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(150, ceil(600000/n)).
Weights file: int32 magic 0x464C5431 ("FLT1"), D, C, 0; then float32 W[D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 150
MAGIC = 0x464C5431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    mu = X.mean(axis=1, keepdims=True)
    var = ((X - mu) ** 2).mean(axis=1, keepdims=True)
    sd = np.sqrt(var)
    sd[sd < 1e-12] = 1.0
    z = (X - mu) / sd
    d1 = np.diff(z, axis=1)
    d2 = np.diff(z, 2, axis=1)
    ex = np.stack([np.abs(z).max(axis=1), np.abs(d1).max(axis=1), np.abs(d2).max(axis=1)], axis=1)
    return np.concatenate([z, d1, d2, ex], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    F = features(X)
    D = F.shape[1]
    # class-balanced sample weights
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (2.0 * np.maximum(cnt[y], 1.0)))
    W = np.zeros((D, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    rng = np.random.default_rng(SEED)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = F[idx], y[idx], w[idx]
            sw = ww / ww.sum()

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * sw[:, None]).astype(np.float32)

            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, C, 0) + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin infer: ./infer weights.bin in.rec N
 * Features per record of k bytes (k>=3), computed in double exactly as train.py:
 * z-scored samples (k), first diffs (k-1), second diffs (k-2), max|z|, max|d1|, max|d2|; D = 3*k.
 * Score = b[c] + sum_j F[j]*W[j][c]; output argmax class (first max wins), one byte per record.
 * Weights: int32 magic 0x464C5431, D, C, 0; float32 W[D][C], b[C]. */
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

/* features of one record; F must hold 3*k doubles. Returns D (=3*k) or 0 if k < 3. */
static long feats(const unsigned char *x, uint32_t k, double *F) {
    if (k < 3) return 0;
    long d = k;
    double mu = 0.0;
    for (long i = 0; i < d; i++) mu += (double)x[i];
    mu /= (double)d;
    double var = 0.0;
    for (long i = 0; i < d; i++) { double e = (double)x[i] - mu; var += e * e; }
    var /= (double)d;
    double sd = sqrt(var);
    if (sd < 1e-12) sd = 1.0;
    double *z = F, *d1 = F + d, *d2 = F + 2 * d - 1;
    double m0 = 0.0, m1 = 0.0, m2 = 0.0;
    for (long i = 0; i < d; i++) {
        z[i] = ((double)x[i] - mu) / sd;
        double a = z[i] < 0 ? -z[i] : z[i];
        if (a > m0) m0 = a;
    }
    for (long i = 0; i < d - 1; i++) {
        d1[i] = z[i + 1] - z[i];
        double a = d1[i] < 0 ? -d1[i] : d1[i];
        if (a > m1) m1 = a;
    }
    for (long i = 0; i < d - 2; i++) {
        d2[i] = z[i + 2] - 2.0 * z[i + 1] + z[i];
        double a = d2[i] < 0 ? -d2[i] : d2[i];
        if (a > m2) m2 = a;
    }
    F[3 * d - 3] = m0; F[3 * d - 2] = m1; F[3 * d - 1] = m2;
    return 3 * d;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464C5431) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t D = hd[1], C = hd[2];
    if (C < 1 || C > 256 || D < 9 || nw != 16 + 4L * ((long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * (size_t)D);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        long dd = feats(xi, k, F);
        if (dd != D) { fprintf(stderr, "item %ld: %u bytes gives %ld features, weights expect %d\n", i, k, dd, D); return 3; }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (long j = 0; j < D; j++) {
            double fj = F[j];
            const float *wj = W + j * C;
            for (int c = 0; c < C; c++) s[c] += (float)(fj * (double)wj[c]);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```