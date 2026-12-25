```hypothesis
Family: label-specfit — a per-window parametric spectral/shape detector with a logistic head (not a per-byte table model).
Idea: anomaly windows differ from normal sinusoid windows in physically meaningful summary statistics, not position-wise
intensity. For each 64-sample window, train.py and infer.c compute identical deterministic features: a 32-bin normalized
DFT magnitude spectrum (detects frequency-change anomalies, which leave a normal-looking but atypical-frequency sinusoid),
max |centered value| (spikes), a CUSUM statistic max|cumsum of centered signal|/d (level shifts give a triangular ramp),
max |first difference| (spike/shift edges), and residual RMS. Features are quantized to 1e-6 so the numpy reference and
the C implementation agree; then a standardized softmax logistic model (Adam, fixed seed) is trained and exported.
Expected: spikes and level shifts are near-trivially separable and frequency changes fall out of the spectrum, so dev
accuracy should clearly beat the per-byte linear table family. A result at or below label-linear accuracy, or a
reproduce-mismatch from C/Python feature drift, would show the family does not work.
Cost: ~4k flops per item, cheaper weights and fewer per-item instructions than an MLP over 64x256 tables.
```

```python
"""label-specfit: per-window spectral + shape features -> standardized softmax logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (all float64, quantized to 1e-6 so the C port matches bit-for-bit in practice):
  32 normalized DFT magnitudes (k = 1..32 cycles/window), max|centered|, CUSUM max|cumsum(centered)|/d,
  max|first difference|, residual RMS after mean removal.
Weights: int32 magic 0x52455331, d, F, C; float64 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-3, 64, 600000, 200
NK = 32
Q = 1e6
MAGIC = 0x52455331


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    c = V - V.mean(axis=1, keepdims=True)
    norm = np.sqrt((c * c).sum(axis=1))
    t = np.arange(d, dtype=np.float64)
    spec = np.empty((n, NK))
    for k in range(1, NK + 1):
        w = 2.0 * math.pi * k * t / d
        sr = c @ np.cos(w)
        si = c @ np.sin(w)
        spec[:, k - 1] = np.sqrt(sr * sr + si * si) / (norm + 1e-12)
    fmax = np.abs(c).max(axis=1)
    cusum = np.abs(np.cumsum(c, axis=1)).max(axis=1) / d
    dmax = np.abs(np.diff(V, axis=1)).max(axis=1)
    rms = norm / math.sqrt(d)
    F = np.concatenate([spec, fmax[:, None], cusum[:, None], dmax[:, None], rms[:, None]], axis=1)
    return np.floor(F * Q + 0.5) / Q


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Fq = features(X)
    F = Fq.shape[1]
    mu = Fq.mean(axis=0)
    sd = np.maximum(Fq.std(axis=0), 1e-12)
    Z = (Fq - mu) / sd
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C))
    b = np.zeros(C)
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
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(axis=0)
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specfit: ./infer weights.bin in.rec N
 * Recomputes the same window features as train.py (float64, same formulas/order), standardizes with the
 * stored mu/sd, and emits the argmax class byte per record. Weights format: see train.py. */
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

static double quant(double f) { return floor(f * 1e6 + 0.5) / 1e6; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x52455331 || d < 2 || F < 1 || C < 1 || C > 256 ||
        nw != 16 + 8L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *W = sd + F;
    const double *B = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d), *c = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * F), *z = malloc(sizeof(double) * F), *s = malloc(sizeof(double) * C);
    int NK = F - 4;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int t = 0; t < d; t++) { v[t] = xi[t] * (8.0 / 255.0) - 4.0; mean += v[t]; }
        mean /= d;
        double ss = 0.0;
        for (int t = 0; t < d; t++) { c[t] = v[t] - mean; ss += c[t] * c[t]; }
        double norm = sqrt(ss);
        for (int j = 0; j < NK; j++) {
            int kf = j + 1;
            double w = 2.0 * M_PI * kf / d, sr = 0.0, si = 0.0;
            for (int t = 0; t < d; t++) {
                double ph = w * t;
                sr += c[t] * cos(ph);
                si += c[t] * sin(ph);
            }
            f[j] = sqrt(sr * sr + si * si) / (norm + 1e-12);
        }
        double fmax = 0.0, cs = 0.0, cusum = 0.0, dmax = 0.0;
        for (int t = 0; t < d; t++) {
            double a = fabs(c[t]);
            if (a > fmax) fmax = a;
            cs += c[t];
            if (fabs(cs) > cusum) cusum = fabs(cs);
            if (t > 0) { double e = fabs(v[t] - v[t - 1]); if (e > dmax) dmax = e; }
        }
        f[NK] = fmax;
        f[NK + 1] = cusum / d;
        f[NK + 2] = dmax;
        f[NK + 3] = norm / sqrt((double)d);
        for (int j = 0; j < F; j++) {
            f[j] = quant(f[j]);
            z[j] = (f[j] - mu[j]) / sd[j];
        }
        for (int cl = 0; cl < C; cl++) {
            double sc = B[cl];
            for (int j = 0; j < F; j++) sc += W[(long)j * C + cl] * z[j];
            s[cl] = sc;
        }
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (s[cl] > s[best]) best = (unsigned char)cl;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```