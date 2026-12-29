```hypothesis
Family: feat-mlp-lite — a fixed feature front-end (raw 64 samples, first and second differences, 10 Goertzel band powers, level-shift and max-|diff| scalars; 201 features, z-scored) feeding one small ReLU hidden layer (H=24), all computed inside infer.c with doubles, no tables over raw bytes.
Why: the three anomaly types live in different views — spikes/level shifts in the difference and level features, frequency change in the Goertzel powers — and past data shows spectral (0.9810 at 7860 instr) and anofeat (0.9815) features beat raw-byte models, while feat-mlp reached 0.9860. A hand-coded 201-feature MLP should sit near the feature-based ceiling (~0.98) at roughly 3–5k instructions per item, beating label-linear's accuracy and the spec point's cost. Class weights correct the 10% imbalance.
Falsification: if dev accuracy lands below ~0.965 (label-linear territory) or above 10k instructions/item, the feature set or hidden width is wrong for this task.
```

```python
"""feat-mlp-lite for the anomaly task: fixed 201-dim feature front-end + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (in this exact order, computed identically in infer.c):
  x[64]  raw samples decoded as b*(8/255)-4
  d1[63] first differences, d2[62] second differences
  gp[10] Goertzel powers at k=1..10 cycles per 64-sample window, /64
  lvl    mean(x[48:64]) - mean(x[0:16])
  mx     max |d1|
Z-scored with training stats (clipped to +-10), balanced class weights, Adam.
Weights file: int32 magic 0x41464D31, d=64, nf, H, C (20-byte header), then float32
mu[nf], sd[nf], W1[nf*H] (row-major feature-major), b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, NF_K = 1, 24, 3e-3, 1e-4, 64, 800000, 300, 10
NF = 64 + 63 + 62 + NF_K + 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    t = np.arange(64, dtype=np.float64)
    gp = []
    for k in range(1, NF_K + 1):
        ang = 2.0 * math.pi * k * t / 64.0
        re = x @ np.cos(ang)
        im = x @ np.sin(ang)
        gp.append((re * re + im * im) / 64.0)
    lvl = x[:, 48:].mean(axis=1) - x[:, :16].mean(axis=1)
    mx = np.abs(d1).max(axis=1)
    return np.concatenate([x, d1, d2] + [g[:, None] for g in gp] + [lvl[:, None], mx[:, None]], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd == 0.0, 1.0, sd)
    Z = np.clip((F - mu) / sd, -10.0, 10.0)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (C * cnt))[y]

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * ww[:, None]) / ww.sum()
            gh = (g @ W2.T) * (a > 0.0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", 0x41464D31, 64, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp-lite: ./infer weights.bin in.rec N
 * Computes the 201-dim feature vector defined in train.py (raw samples, d1, d2,
 * 10 Goertzel powers, level shift, max|d1|), z-scores it with the stored stats,
 * applies one ReLU layer, outputs the argmax class byte (first max wins).
 * Format: int32 magic 0x41464D31, d, nf, H, C; float32 mu[nf], sd[nf],
 * W1[nf*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NF_K 10
#define NF (64 + 63 + 62 + NF_K + 2)
#define MAGIC 0x41464D31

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[5]; memcpy(hd, wb, 20);
    if (hd[0] != (int32_t)MAGIC || hd[1] != 64 || hd[2] != NF ||
        hd[3] < 1 || hd[3] > 256 || hd[4] < 1 || hd[4] > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int H = hd[3], C = hd[4];
    long need = 20 + 4L * (2L * NF + (long)NF * H + H + (long)H * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 20), *sd = mu + NF;
    const float *W1 = sd + NF, *b1 = W1 + (long)NF * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double f[NF], hbuf[256], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double xv[64], d1[63];
        for (int j = 0; j < 64; j++) xv[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < 63; j++) d1[j] = xv[j + 1] - xv[j];
        for (int j = 0; j < 64; j++) f[j] = xv[j];
        for (int j = 0; j < 63; j++) f[64 + j] = d1[j];
        for (int j = 0; j < 62; j++) f[127 + j] = xv[j + 2] - 2.0 * xv[j + 1] + xv[j];
        for (int kk = 1; kk <= NF_K; kk++) {
            double re = 0.0, im = 0.0;
            for (int tt = 0; tt < 64; tt++) {
                double ang = 2.0 * M_PI * kk * tt / 64.0;
                re += xv[tt] * cos(ang);
                im += xv[tt] * sin(ang);
            }
            f[189 + kk - 1] = (re * re + im * im) / 64.0;
        }
        double l0 = 0.0, l1 = 0.0;
        for (int j = 0; j < 16; j++) { l0 += xv[j]; l1 += xv[48 + j]; }
        f[199] = l1 / 16.0 - l0 / 16.0;
        double mx = fabs(d1[0]);
        for (int j = 1; j < 63; j++) if (fabs(d1[j]) > mx) mx = fabs(d1[j]);
        f[200] = mx;
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            if (z > 10.0) z = 10.0; else if (z < -10.0) z = -10.0;
            f[j] = z;
        }
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            const float *wr = W1 + (long)u;
            for (int j = 0; j < NF; j++) a += f[j] * (double)wr[(long)j * H];
            hbuf[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double s = (double)b2[c];
            for (int u = 0; u < H; u++) s += hbuf[u] * (double)W2[(long)u * C + c];
            sc[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```