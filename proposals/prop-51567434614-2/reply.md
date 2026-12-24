```hypothesis
Family: label-spectrofeat — a small MLP over hand-crafted signal features of the 64-sample window
(demeaned/level stats, first/second-difference energies, a spike score = max deviation from the
neighbour midpoint, half-window mean/std contrast, and the first 16 DFT magnitudes plus a high/low
frequency energy ratio and dominant-bin index). The three anomaly types are exactly what these
features expose: spikes dominate the spike score and second differences, level shifts dominate the
half-window contrast, and frequency changes dominate the spectral shape. A 16-unit MLP on ~27
standardized features should separate classes far more easily than 64 raw z-scored byte features
through a table model (label-linear/MLP), at much lower train and inference cost (no 256-entry
per-byte tables). If dev accuracy does not beat label-linear (or the MLP overfits), the hypothesis
fails; the fallback would be a plain logistic variant (H=0), which we also expect to be competitive.
```

```python
"""label-spectrofeat: MLP on hand-crafted spectral/temporal features for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (dequantized x = b*8/255-4): mean, std, mean/max |d1|, mean/max |d2|,
spike score, half-window mean gap, log std ratio, DFT magnitudes k=1..16, high/low freq ratio,
dominant bin. Standardized, then one ReLU layer (H=16) + softmax, balanced class weights,
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights file: int32 magic 0x314E4146 ("FAN1"), NF, H, C; float32 mu[NF], sd[NF],
W1[NF*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x314E4146


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, axis=2)
    spike = np.abs(x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) / 2.0).max(axis=1)
    m1 = np.abs(d1).mean(axis=1); mx1 = np.abs(d1).max(axis=1)
    m2 = np.abs(d2).mean(axis=1); mx2 = np.abs(d2).max(axis=1)
    hd = np.abs(x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1))
    s1 = x[:, :32].std(axis=1); s2 = x[:, 32:].std(axis=1)
    lsr = np.log((s2 + 1e-3) / (s1 + 1e-3))
    F = np.fft.rfft(x, axis=1)
    amp = np.abs(F[:, 1:17]) * 2.0 / x.shape[1]
    lo = amp[:, :9].sum(axis=1); hi = amp[:, 9:].sum(axis=1)
    hf = hi / (lo + 1e-9)
    am = amp.argmax(axis=1).astype(np.float64)
    return np.column_stack([x.mean(1), x.std(1), m1, mx1, m2, mx2, spike, hd, lsr,
                            amp, hf, am])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = feats(X)
    nf = V.shape[1]
    mu, sd = V.mean(0), V.std(0); sd[sd == 0] = 1.0
    Z = ((V - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = (n / (C * np.maximum(cnt, 1.0))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32); b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32); b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            w = cw[yy][:, None]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * w / w.sum()).astype(np.float32)

            a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spectrofeat: ./infer weights.bin in.rec N
 * Recomputes the spectral/temporal features of train.py in double, standardizes with stored
 * mu/sd, runs the stored ReLU MLP, writes one byte (argmax class, first max wins) per record.
 * Format: int32 magic 0x314E4146, NF, H, C; float32 mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C]. */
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

#define MAXF 64
#define MAXH 256
#define MAXC 4
#define D 64

static void features(const unsigned char *xb, double *f, int *nf_out) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double mean = 0; for (int i = 0; i < D; i++) mean += x[i]; mean /= D;
    double var = 0; for (int i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean); var /= D;
    double std = sqrt(var);
    double m1 = 0, mx1 = 0, m2 = 0, mx2 = 0, spike = 0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(x[i + 1] - x[i]); m1 += a; if (a > mx1) mx1 = a; }
    m1 /= D - 1;
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]); m2 += a; if (a > mx2) mx2 = a;
        double s = fabs(x[i + 1] - (x[i] + x[i + 2]) / 2.0); if (s > spike) spike = s;
    }
    m2 /= D - 2;
    double m0 = 0, m32 = 0, v1 = 0, v2 = 0;
    for (int i = 0; i < 32; i++) m0 += x[i]; m0 /= 32;
    for (int i = 32; i < D; i++) m32 += x[i]; m32 /= 32;
    for (int i = 0; i < 32; i++) v1 += (x[i] - m0) * (x[i] - m0);
    for (int i = 32; i < D; i++) v2 += (x[i] - m32) * (x[i] - m32);
    double s1 = sqrt(v1 / 32), s2 = sqrt(v2 / 32);
    double hd = fabs(m0 - m32), lsr = log((s2 + 1e-3) / (s1 + 1e-3));
    int nf = 0;
    f[nf++] = mean; f[nf++] = std; f[nf++] = m1; f[nf++] = mx1;
    f[nf++] = m2; f[nf++] = mx2; f[nf++] = spike; f[nf++] = hd; f[nf++] = lsr;
    double amp[16], lo = 0, hi = 0; int am = 0;
    for (int k = 1; k <= 16; k++) {
        double cs = 0, sn = 0;
        for (int i = 0; i < D; i++) {
            double ph = 2.0 * M_PI * k * i / D;
            cs += x[i] * cos(ph); sn -= x[i] * sin(ph);
        }
        amp[k - 1] = 2.0 * sqrt(cs * cs + sn * sn) / D;
        f[nf++] = amp[k - 1];
        if (k <= 9) lo += amp[k - 1]; else hi += amp[k - 1];
        if (amp[k - 1] > amp[am]) am = k - 1;
    }
    f[nf++] = hi / (lo + 1e-9);
    f[nf++] = (double)am;
    *nf_out = nf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314E4146) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf < 1 || nf > MAXF || H < 1 || H > MAXH || C < 1 || C > MAXC ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], z[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        int got; features(xi, f, &got);
        if (got != nf) { fprintf(stderr, "feature mismatch\n"); return 3; }
        for (int j = 0; j < nf; j++) z[j] = (f[j] - mu[j]) / sd[j];
        double s[MAXC];
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            const float *w = W1 + (long)u * nf;
            for (int j = 0; j < nf; j++) a += z[j] * w[j];
            if (a > 0) { const float *v = W2 + (long)u * C; for (int c = 0; c < C; c++) s[c] += a * v[c]; }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        putchar(best);
    }
    return 0;
}
```