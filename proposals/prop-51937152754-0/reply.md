```hypothesis
Family: label-resfeat — a linear classifier over hand-crafted anomaly features of the 64-byte window:
raw samples (64), first differences (63), second differences (62), and 6 scalar descriptors:
max/mean deviation from a 5-sample local mean (catches ±8sd spikes), and mean |first|/|second|
difference in the first vs second half (catches level shifts via a large first difference and
frequency changes via a curvature shift between halves). A single linear model over these
standardized features should separate all three injected anomaly types from baseline noisy
sinusoids far better than a linear model on raw byte tables (label-linear), because the
discriminating signal is in local contrast, not absolute phase-aligned values. Trained as
softmax logistic regression (full-batch Adam, deterministic). Failure mode: if the dev accuracy
does not exceed label-linear's (e.g. anomalies are phase-locked so raw tables already suffice),
or if feature computation costs push per-item time above label-linear, the family does not help.
```

```python
"""label-resfeat: linear anomaly detector over hand-crafted residual/derivative features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
Features per 64-byte window: raw x (64), d1 (63), d2 (62), scalars e0..e5:
  e0 = max_j |x[j] - localmean5(j)|, e1 = mean_j |x[j] - localmean5(j)| (clamped window)
  e2/e3 = mean |d1| over j<31 / j>=31, e4/e5 = mean |d2| over j<31 / j>=31   (F = 195)
Standardized by train mean/std; softmax logistic regression, full-batch Adam.
Weights: int32 magic 0x31534652, F, C; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 800, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    idx = np.arange(64)
    xm = np.zeros_like(x)
    for off in (-2, -1, 0, 1, 2):
        xm += x[:, np.clip(idx + off, 0, 63)]
    xm /= 5.0
    dev = np.abs(x - xm)
    h = 31
    e = np.stack([dev.max(axis=1), dev.mean(axis=1),
                  np.abs(d1[:, :h]).mean(axis=1), np.abs(d1[:, h:]).mean(axis=1),
                  np.abs(d2[:, :h]).mean(axis=1), np.abs(d2[:, h:]).mean(axis=1)], axis=1)
    return np.concatenate([x, d1, d2, e], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X[:1]).shape[1]
    Z = feats(X)
    mu, sd = Z.mean(axis=0), Z.std(axis=0)
    sd[sd == 0] = 1.0
    Zs = ((Z - mu) / sd).astype(np.float64)
    n = Zs.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, F)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        S = Zs @ W.T + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = G.T @ Zs + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x31534652, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N — linear model over residual/derivative features.
 * Weights: int32 magic 0x31534652, F, C; float32 mu[F], sd[F], W[C][F], b[C]. Output: 1 byte class. */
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

#define D 64
#define ND1 (D - 1)
#define ND2 (D - 2)
#define NE 6
#define FMAX (D + ND1 + ND2 + NE)

static void features(const unsigned char *xb, float *z, const float *mu, const float *sd) {
    float x[D], d1[ND1], d2[ND2], f[FMAX];
    int j;
    for (j = 0; j < D; j++) x[j] = (float)xb[j];
    for (j = 0; j < ND1; j++) d1[j] = x[j + 1] - x[j];
    for (j = 0; j < ND2; j++) d2[j] = x[j + 2] - 2.0f * x[j + 1] + x[j];
    float dev[D], sum = 0.0f;
    for (j = 0; j < D; j++) {
        int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > D - 1 ? D - 1 : j + 2;
        float lm = 0.0f;
        for (int k = lo; k <= hi; k++) lm += x[k];
        lm /= (float)(hi - lo + 1);
        dev[j] = x[j] - lm;
        if (dev[j] < 0) dev[j] = -dev[j];
    }
    float e0 = dev[0], e1 = 0.0f;
    for (j = 0; j < D; j++) { if (dev[j] > e0) e0 = dev[j]; e1 += dev[j]; }
    e1 /= (float)D;
    float a1 = 0, a2 = 0, b1 = 0, b2 = 0;
    for (j = 0; j < 31; j++) { float t = d1[j] < 0 ? -d1[j] : d1[j]; a1 += t;
                               t = d2[j] < 0 ? -d2[j] : d2[j]; a2 += t; }
    for (j = 31; j < ND1; j++) { float t = d1[j] < 0 ? -d1[j] : d1[j]; b1 += t; }
    for (j = 31; j < ND2; j++) { float t = d2[j] < 0 ? -d2[j] : d2[j]; b2 += t; }
    float e[NE] = {e0, e1, a1 / 31.0f, b1 / (float)(ND1 - 31), a2 / 31.0f, b2 / (float)(ND2 - 31)};
    for (j = 0; j < D; j++) f[j] = x[j];
    for (j = 0; j < ND1; j++) f[D + j] = d1[j];
    for (j = 0; j < ND2; j++) f[D + ND1 + j] = d2[j];
    for (j = 0; j < NE; j++) f[D + ND1 + ND2 + j] = e[j];
    for (j = 0; j < FMAX; j++) z[j] = (f[j] - mu[j]) / sd[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31534652) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > FMAX || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[FMAX], *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, z, mu, sd);
        for (int c = 0; c < C; c++) {
            float v = b[c];
            const float *wc = W + (long)c * F;
            for (int j = 0; j < F; j++) v += wc[j] * z[j];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```