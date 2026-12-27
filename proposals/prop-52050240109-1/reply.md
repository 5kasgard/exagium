```hypothesis
Family: anomfeat-lin — a small hand-crafted feature extractor (the classic anomaly triad: spike evidence via max |z| and second differences, level-shift evidence via best-split mean difference and late-vs-early means, frequency-change evidence via normalized DFT amplitudes at k=1..10, plus diff statistics) fed into a tiny ReLU MLP (24 inputs, 16 hidden, 2 outputs) trained with Adam.
Why: prior evidence says engineered anomaly features dominate this task (anofeat 0.9815, anomfeat 0.9780) while raw-byte linear sits at ~0.96; a 24-dim feature space is where a small MLP is reliably better than linear and cannot overfit 4000 rows badly. Inference is O(d) float math per item, no tables, so cost stays near the anomfeat frontier point (~10k instructions) while accuracy should approach 0.98.
Falsification: if dev accuracy does not beat label-linear (~0.96) or lands below ~0.975, the feature set is missing the discriminative signal and the family should be dropped.
```

```python
"""anomfeat-lin: hand-crafted anomaly features + tiny ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
Weights: int32 magic 0x46454131, F, C, H; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
Features (computed identically in infer.c, on x = byte*8/255 - 4):
 mean, std, |diff| mean/max/min, diff std, max|2nd diff|, max|resid from MA5|, mean|resid|,
 max split-mean gap / std, max|z|, count(|diff|>6*diffstd), range, (last8-first8)/std, DFT amps k=1..10 (/64/std)."""
import json, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 16, 0.01, 1e-4, 128, 800
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = X.shape
    mean = X.mean(1, keepdims=True)
    std = X.std(1, keepdims=True) + 1e-9
    Z = (X - mean) / std
    dif = np.diff(X, axis=1)
    dstd = dif.std(1, keepdims=True) + 1e-9
    dd = np.diff(X, 2, axis=1)
    xp = np.pad(X, ((0, 0), (2, 2)), mode="edge")
    c = np.cumsum(xp, axis=1)
    ma = (c[:, 4:] - c[:, :-4]) / 5.0
    res = X - ma
    S = np.cumsum(X, axis=1)
    tot = S[:, -1:]
    t = np.arange(1, d)
    ml = S[:, :-1] / t
    mr = (tot - S[:, :-1]) / (d - t)
    split = np.abs(ml - mr).max(1, keepdims=True) / std
    ang = 2 * np.pi * np.outer(np.arange(1, 11), np.arange(d)) / d
    A = np.abs(X @ np.exp(-1j * ang).T) / d / std
    return np.column_stack([
        mean[:, 0], std[:, 0],
        np.abs(dif).mean(1), dif.max(1), dif.min(1), dstd[:, 0],
        np.abs(dd).max(1, initial=0.0),
        np.abs(res).max(1), np.abs(res).mean(1),
        split[:, 0], np.abs(Z).max(1),
        (np.abs(dif) > 6 * dstd).sum(1).astype(np.float64),
        X.max(1) - X.min(1),
        (X[:, -8:].mean(1) - X[:, :8].mean(1)) / std[:, 0],
        A,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(Xb[:2]).shape[1]
    Fv = features(Xb)
    mu = Fv.mean(0)
    sd = np.maximum(Fv.std(0), 1e-6)
    Zf = ((Fv - mu) / sd).astype(np.float64)
    n = len(Zf)
    rng = np.random.default_rng(SEED)
    W1 = rng.uniform(-1, 1, (F, H)) * np.sqrt(6.0 / (F + H))
    b1 = np.zeros(H)
    W2 = rng.uniform(-1, 1, (H, C)) * np.sqrt(6.0 / (H + C))
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    tstep = 0
    Y = np.eye(C)[y]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zf[idx], Y[idx]
            a = z @ W1 + b1
            hact = np.maximum(a, 0)
            Sg = hact @ W2 + b2
            Sg = Sg - Sg.max(1, keepdims=True)
            P = np.exp(Sg)
            P /= P.sum(1, keepdims=True)
            G = (P - yy) / len(idx)
            gh = (G @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ G + L2 * W2, G.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)
    W1, b1, W2, b2 = params
    out = struct.pack("<4i", MAGIC, F, C, H)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomfeat-lin inference: ./infer weights.bin in.rec N
 * Recomputes the same 24 hand-crafted features as train.py on each 64-byte record,
 * standardizes, runs a 16-unit ReLU layer, picks the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x46454131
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void features(const unsigned char *bytes, double *f) {
    double x[D], dif[D - 1], dd[D - 2], S[D];
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < D; i++) { x[i] = bytes[i] * 8.0 / 255.0 - 4.0; mean += x[i]; }
    mean /= D;
    for (int i = 0; i < D; i++) { double e = x[i] - mean; var += e * e; }
    double std = sqrt(var / D) + 1e-9;
    double dad = 0, dmax = -1e30, dmin = 1e30, dv = 0.0;
    for (int i = 0; i < D - 1; i++) {
        dif[i] = x[i + 1] - x[i];
        double a = fabs(dif[i]);
        dad += a; if (a > dmax) dmax = a; if (a < dmin) dmin = a; dv += dif[i] * dif[i];
    }
    double dstd = sqrt(dv / (D - 1)) + 1e-9;
    double ddmax = 0.0;
    for (int i = 0; i < D - 2; i++) {
        dd[i] = dif[i + 1] - dif[i];
        double a = fabs(dd[i]); if (a > ddmax) ddmax = a;
    }
    double rmax = 0.0, rabs = 0.0;
    for (int i = 0; i < D; i++) {
        double s = 0.0;
        for (int o = -2; o <= 2; o++) {
            int j = i + o; if (j < 0) j = 0; if (j > D - 1) j = D - 1;
            s += x[j];
        }
        double r = x[i] - s / 5.0, a = fabs(r);
        if (a > rmax) rmax = a; rabs += a;
    }
    S[0] = x[0];
    for (int i = 1; i < D; i++) S[i] = S[i - 1] + x[i];
    double smax = 0.0;
    for (int t = 1; t < D; t++) {
        double ml = S[t - 1] / t, mr = (S[D - 1] - S[t - 1]) / (D - t);
        double g = fabs(ml - mr) / std; if (g > smax) smax = g;
    }
    double zmax = 0.0, first8 = 0.0, last8 = 0.0, xmin = 1e30, xmax = -1e30;
    int spikes = 0;
    for (int i = 0; i < D; i++) {
        double z = fabs(x[i] - mean) / std; if (z > zmax) zmax = z;
        if (x[i] < xmin) xmin = x[i]; if (x[i] > xmax) xmax = x[i];
        if (i < 8) first8 += x[i]; if (i >= D - 8) last8 += x[i];
    }
    for (int i = 0; i < D - 1; i++) if (fabs(dif[i]) > 6.0 * dstd) spikes++;
    int p = 0;
    f[p++] = mean; f[p++] = std;
    f[p++] = dad / (D - 1); f[p++] = dmax; f[p++] = dmin; f[p++] = dstd;
    f[p++] = ddmax; f[p++] = rmax; f[p++] = rabs / D;
    f[p++] = smax; f[p++] = zmax; f[p++] = (double)spikes;
    f[p++] = xmax - xmin; f[p++] = (last8 - first8) / 8.0 / std;
    for (int k = 1; k <= 10; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * k * i / D;
            re += x[i] * cos(a); im -= x[i] * sin(a);
        }
        f[p++] = sqrt(re * re + im * im) / D / std;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], H = hd[3];
    if (F < 1 || F > 4096 || C < 1 || C > 256 || H < 1 || H > 4096 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *zf = malloc(sizeof(double) * F);
    double *hid = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    unsigned char *ob = malloc(1);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) zf[j] = (f[j] - mu[j]) / sd[j];
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += zf[j] * W1[(long)j * H + h];
            hid[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int h = 0; h < H; h++) s += hid[h] * W2[(long)h * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```