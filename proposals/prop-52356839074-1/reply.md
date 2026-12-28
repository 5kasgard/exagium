```hypothesis
Family: spectrores-mlp — hand-built spectral + residual features (12 DFT magnitudes, spike stats vs a moving-average smoother, half-window mean shift, first/second-difference maxima, residual std) feeding a small standardized ReLU MLP (19→24→2).
Why: the three anomaly modes are linearly visible in these features — spikes/level shifts appear in the residual and shift stats, frequency changes move energy across DFT bins — while raw-byte linear/MLP-table models must waste capacity rediscovering them from 64 z-scored bytes. A shallow MLP on ~19 informative, standardized features should separate classes almost linearly, beating label-linear's table argmax, at inference cost of ~1.5k mults per item (well under the 5599-instr frontier point).
Evidence of failure: if dev accuracy stays ≤ label-linear's (~0.96) or the features dominate cost without accuracy gain, the hypothesis is wrong; also any train/infer feature mismatch will show as a large train-vs-dev gap.
```
```python
"""spectrores-mlp: spectral + residual anomaly features -> small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, deterministic)
Features per 64-byte window (decoded x = b*8/255 - 4):
  12 DFT magnitudes |X_j|/64, j=1..12;
  max/mean |x - movavg7| (edge-padded), std(x), mean(x[32:])-mean(x[:32]),
  max|diff1(x)|, max|diff2(x)|, std(x - movavg7).  -> F = 19 features, z-scored with train stats.
MLP F->H(24)->C, ReLU, Adam lr 3e-3, L2 1e-4, batch 64, epochs min(150, ceil(600000/n)).
Weights: int32 magic 0x41464531 ("AFE1"), F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

NBINS, H = 12, 24
MAGIC = 0x41464531
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 150


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    F = np.empty((n, NBINS + 7), dtype=np.float64)
    F[:, :NBINS] = np.abs(np.fft.rfft(x, axis=1)[:, 1:NBINS + 1]) / x.shape[1]
    pad = np.pad(x, ((0, 0), (3, 3)), mode="edge")
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(pad, axis=1)], axis=1)
    sm = (c[:, 7:] - c[:, :-7]) / 7.0
    r = x - sm
    o = NBINS
    F[:, o] = np.abs(r).max(1)
    F[:, o + 1] = np.abs(r).mean(1)
    F[:, o + 2] = x.std(1)
    F[:, o + 3] = x[:, 32:].mean(1) - x[:, :32].mean(1)
    F[:, o + 4] = np.abs(np.diff(x, axis=1)).max(1)
    F[:, o + 5] = np.abs(np.diff(x, 2, axis=1)).max(1)
    F[:, o + 6] = r.std(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fraw = features(X)
    n, F = Fraw.shape
    mu = Fraw.mean(0)
    sd = Fraw.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((Fraw - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hact = np.maximum(S, 0)
            Sc = hact @ W2 + b2
            Sc = Sc - Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* spectrores-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 19 spectral/residual features (identical definition to train.py) per 64-byte
 * record, standardizes with stored mu/sd, runs the F->H->C ReLU MLP in double, argmax class.
 * Weights: int32 magic 0x41464531, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NBINS 12
#define WIN 64
#define MAGIC 0x41464531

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
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 256 || H < 1 || H > 256 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    /* trig tables for the 12 DFT bins */
    double *ct = malloc(sizeof(double) * NBINS * WIN), *st = malloc(sizeof(double) * NBINS * WIN);
    for (int b = 0; b < NBINS; b++)
        for (int i = 0; i < WIN; i++) {
            double a = 2.0 * M_PI * (b + 1) * i / WIN;
            ct[(long)b * WIN + i] = cos(a); st[(long)b * WIN + i] = sin(a);
        }
    double *xs = malloc(WIN * sizeof(double)), *sm = malloc(WIN * sizeof(double));
    double *res = malloc(WIN * sizeof(double)), *fv = malloc((size_t)F * sizeof(double));
    double *hid = malloc((size_t)H * sizeof(double)), *sc = malloc((size_t)C * sizeof(double));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != WIN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WIN); return 3; }
        for (int j = 0; j < WIN; j++) xs[j] = xi[j] * (8.0 / 255.0) - 4.0;
        for (int b = 0; b < NBINS && b < F; b++) {
            double re = 0, im = 0;
            for (int j = 0; j < WIN; j++) { re += xs[j] * ct[(long)b * WIN + j]; im += xs[j] * st[(long)b * WIN + j]; }
            fv[b] = sqrt(re * re + im * im) / WIN;
        }
        if (F < NBINS + 7) { fprintf(stderr, "bad feature count\n"); return 3; }
        int o = NBINS;
        double mxr = 0, mr = 0, mx1 = 0, mx2 = 0;
        for (int j = 0; j < WIN; j++) {
            double s = 0;
            for (int q = j - 3; q <= j + 3; q++) {
                int qq = q < 0 ? 0 : (q > WIN - 1 ? WIN - 1 : q);
                s += xs[qq];
            }
            sm[j] = s / 7.0;
            res[j] = xs[j] - sm[j];
            double ar = fabs(res[j]);
            if (ar > mxr) mxr = ar;
            mr += ar;
        }
        mr /= WIN;
        double m1 = 0, m2 = 0;
        for (int j = 0; j < WIN; j++) {
            if (j < WIN / 2) m1 += xs[j]; else m2 += xs[j];
        }
        m1 /= WIN / 2; m2 /= WIN / 2;
        for (int j = 0; j + 1 < WIN; j++) { double a = fabs(xs[j + 1] - xs[j]); if (a > mx1) mx1 = a; }
        for (int j = 0; j + 2 < WIN; j++) { double a = fabs(xs[j + 2] - 2.0 * xs[j + 1] + xs[j]); if (a > mx2) mx2 = a; }
        double mx = 0, mss = 0, mrs = 0;
        for (int j = 0; j < WIN; j++) { mx += xs[j]; mss += xs[j] * xs[j]; mrs += res[j] * res[j]; }
        mx /= WIN;
        double vx = mss / WIN - mx * mx; if (vx < 0) vx = 0;
        double vr = mrs / WIN - mr * mr; if (vr < 0) vr = 0;
        fv[o] = mxr; fv[o + 1] = mr; fv[o + 2] = sqrt(vx);
        fv[o + 3] = m2 - m1; fv[o + 4] = mx1; fv[o + 5] = mx2; fv[o + 6] = sqrt(vr);
        for (int j = 0; j < F; j++) fv[j] = (fv[j] - (double)mu[j]) / ((double)sd[j]);
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < F; j++) a += fv[j] * (double)w[(long)j * H];
            hid[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = (double)b2[c];
            const float *w = W2 + (long)c;
            for (int u = 0; u < H; u++) a += hid[u] * (double)w[(long)u * C];
            sc[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```