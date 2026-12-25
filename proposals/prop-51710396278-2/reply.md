```hypothesis
Family: label-dsp — logistic regression over hand-crafted DSP features of the 64-sample window
(raw z-scored bytes, first and second differences, spike score = max |x - 5-point running median|,
split-point mean-shift score, and DFT magnitudes at bins k=1..8), standardized on train stats.

Why: the anomalies are generative local events — an impulsive spike (caught by the median residual),
a level shift (caught by the best split mean difference), and a frequency change (caught by the DFT
bin magnitudes) — while the carrier is a smooth sinusoid. A linear model on these near-sufficient
statistics should separate classes almost linearly, unlike label-linear whose per-byte tables see
no temporal/spectral structure and must approximate frequency changes sample-by-sample.

Cheap inference: ~200 features and one dot product per item, no hidden layer, so cost per item is
close to label-linear's despite richer features.

Falsification: if dev accuracy does not exceed label-linear (e.g. frequency-change windows remain
missed), or the spike/shift scalars add nothing (accuracy within noise at similar ns/item), the
family does not earn its place.
```

```python
"""DSP-feature linear family for fixed-size ordinal byte windows (label tasks).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window of d bytes: raw bytes (d), first diffs (d-1), second diffs (d-2),
spike score max_i |x_i - median5_i| (1), best split mean-shift score (1), DFT magnitudes k=1..8 (8).
F = 3d + 7. Softmax logistic regression on standardized features: Adam lr 3e-2, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x31505344 ("DSP1"), d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 100
MAGIC = 0x31505344  # "DSP1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def med5(x):
    pad = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    w = np.stack([pad[:, i:i + x.shape[1]] for i in range(5)], axis=0)
    return np.median(w, axis=0)


def features(X):
    xf = X.astype(np.float64)
    d = xf.shape[1]
    d1 = np.diff(xf, axis=1)
    d2 = np.diff(d1, axis=1)
    spike = np.abs(xf - med5(xf)).max(axis=1, keepdims=True)
    c = np.cumsum(xf, axis=1)
    tot = c[:, -1:]
    shift = np.zeros((len(xf), 1))
    for t in range(4, d - 3):
        shift = np.maximum(shift, np.abs(c[:, t - 1:t] / t - (tot - c[:, t - 1:t]) / (d - t)))
    j = np.arange(d)
    amps = []
    for k in range(1, 9):
        ang = -2.0 * math.pi * k * j / d
        amps.append(np.abs(xf @ np.cos(ang) + 1j * (xf @ np.sin(ang))) / 32.0)
    return np.concatenate([xf, d1, d2, spike, shift, np.stack(amps, axis=1)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 3 * d + 7
    Z = features(X)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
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
            P = (P / len(yy)).astype(np.float32)
            gW = z.T @ P + L2 * W
            gb = P.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* DSP-feature linear family: ./infer weights.bin in.rec N
 * Recomputes the train.py feature vector per window (F = 3d + 7 features: raw bytes, first and
 * second diffs, spike score vs running median-5, best split mean shift, DFT magnitudes k=1..8),
 * standardizes with stored mu/sd and applies a linear softmax layer; outputs the argmax class
 * (first max wins). Format: int32 magic 0x31505344, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PI = 3.14159265358979323846;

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

/* median of x[clamp(i-2..i+2)] with edge clamping, matching numpy edge padding */
static float med5_at(const float *x, int d, int i) {
    float w[5];
    for (int o = -2; o <= 2; o++) {
        int j = i + o;
        if (j < 0) j = 0;
        if (j > d - 1) j = d - 1;
        w[o + 2] = x[j];
    }
    qsort(w, 5, sizeof(float), cmpf);
    return w[2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31505344) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 3 || C < 1 || C > 256 || F != 3 * d + 7 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    /* trig tables for DFT bins k=1..8 */
    double *ctab = malloc(sizeof(double) * 8 * d), *stab = malloc(sizeof(double) * 8 * d);
    for (int k = 0; k < 8; k++)
        for (int j = 0; j < d; j++) {
            double a = -2.0 * PI * (k + 1) * j / d;
            ctab[k * d + j] = cos(a); stab[k * d + j] = sin(a);
        }
    float *fv = malloc(sizeof(float) * F);
    float *sc = malloc(sizeof(float) * C);
    double *pre = malloc(sizeof(double) * (d + 1));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) fv[j] = (float)xi[j];
        for (int j = 0; j < d - 1; j++) fv[d + j] = (float)xi[j + 1] - (float)xi[j];
        for (int j = 0; j < d - 2; j++) fv[2 * d - 1 + j] = fv[d + j + 1] - fv[d + j];
        int off = 3 * d - 3;
        float spike = 0.0f;
        for (int j = 0; j < d; j++) {
            float r = fv[j] - med5_at(fv, d, j);
            if (r < 0) r = -r;
            if (r > spike) spike = r;
        }
        fv[off++] = spike;
        pre[0] = 0.0;
        double tot = 0.0;
        for (int j = 0; j < d; j++) { pre[j + 1] = pre[j] + xi[j]; tot += xi[j]; }
        double shift = 0.0;
        for (int t = 4; t <= d - 4; t++) {
            double m = fabs(pre[t] / t - (tot - pre[t]) / (d - t));
            if (m > shift) shift = m;
        }
        fv[off++] = (float)shift;
        for (int kk = 0; kk < 8; kk++) {
            double re = 0.0, im = 0.0;
            const double *cc = ctab + kk * d, *ss = stab + kk * d;
            for (int j = 0; j < d; j++) { re += xi[j] * cc[j]; im += xi[j] * ss[j]; }
            fv[off + kk] = (float)(sqrt(re * re + im * im) / 32.0);
        }
        off += 8;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < F; f++) {
                float zf = (fv[f] - mu[f]) / sd[f];
                s += (double)W[(long)f * C + c] * zf;
            }
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```