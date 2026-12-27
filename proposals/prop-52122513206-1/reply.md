```hypothesis
Family: spec-mlp — a small MLP over 21 deterministic "spectral + shape" features per window (mean/std,
log DFT magnitudes k=1..6, per-half 32-point spectral power ratios k=1..8 for frequency-change and
level-shift detection, second-difference spike ratio, and residual stats after removing the dominant
sinusoid). Anomalies here are exactly spike / level shift / frequency change, so hand-built physical
features should separate classes far better than raw byte tables (label-linear 0.9595) while costing
only a few thousand instructions per item (all features are O(64) dot products). Trained as a 16-unit
ReLU MLP with Adam, exported as float32 weights; features are computed identically in C and rounded
through float32 to keep train/infer consistent. Falsification: dev accuracy <= 0.9595 (label-linear)
or cost above ~10k instructions/item would show the features do not capture the injected anomalies.
```

```python
"""Spectral-shape MLP for anomaly windows (family spec-mlp).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
21 deterministic features per 64-sample window: mean, std, log DFT magnitudes (k=1..6), per-half
32-point spectral power ratios (k=1..8), normalized half-mean shift, second-difference spike ratio
and magnitude, residual std and max after removing the dominant full-window sinusoid. Features are
rounded through float32 (matching infer.c), standardized with train stats, then a 16-unit ReLU MLP
is trained with Adam (lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n))).
Weights: int32 magic 0x53504531, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53504531
N = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_feats(xb):
    x = (np.frombuffer(xb, dtype=np.uint8).astype(np.float64) - 127.5) * (8.0 / 255.0)
    f = []
    mu = x.mean()
    sd = x.std()
    sds = sd if sd > 1e-9 else 1e-9
    f.append(mu)
    f.append(sd)
    t = np.arange(N)
    for k in range(1, 7):
        ang = 2 * np.pi * k * t / N
        c = np.dot(x, np.cos(ang))
        s = np.dot(x, np.sin(ang))
        f.append(np.log1p(2 * math.hypot(c, s) / N))
    def spec(h):
        hh = np.arange(len(h))
        out = []
        for k in range(1, 9):
            ang = 2 * np.pi * k * hh / len(h)
            c = np.dot(h, np.cos(ang))
            s = np.dot(h, np.sin(ang))
            out.append(c * c + s * s)
        return np.array(out)
    P1, P2 = spec(x[:32]), spec(x[32:])
    f.extend((P2 - P1) / (P1 + P2 + 1e-9))
    f.append((x[32:].mean() - x[:32].mean()) / sds)
    r = x[1:-1] - (x[:-2] + x[2:]) / 2
    rmax = np.abs(r).max()
    f.append(rmax / sds)
    f.append(rmax)
    bp, bk, bc, bs = -1.0, 1, 0.0, 0.0
    for k in range(1, 9):
        ang = 2 * np.pi * k * t / N
        c = np.dot(x, np.cos(ang))
        s = np.dot(x, np.sin(ang))
        p = c * c + s * s
        if p > bp:
            bp, bk, bc, bs = p, k, c, s
    a, b = 2 * bc / N, 2 * bs / N
    ang = 2 * np.pi * bk * t / N
    res = x - (a * np.cos(ang) + b * np.sin(ang))
    f.append(res.std())
    f.append(np.abs(res).max() / sds)
    return np.array(f, dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fm = np.stack([compute_feats(r) for r in recs])          # (n, 21) float64
    Fm = Fm.astype(np.float32).astype(np.float64)            # match infer.c rounding
    F = Fm.shape[1]
    mu = Fm.mean(axis=0)
    sd = Fm.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = (Fm - mu) / sd
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
    b1 = np.zeros(H, np.float64)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C, np.float64)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P / len(yy)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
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
/* Spectral-shape MLP for anomaly windows: ./infer weights.bin in.rec N
 * Computes the same 21 features as train.py (rounded through float32), standardizes with the
 * stored stats, runs a ReLU MLP, outputs the argmax class byte. Format: see train.py. */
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

static void feats(const unsigned char *xb, double *f) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0);
    double mu = 0, sd = 0;
    for (int i = 0; i < 64; i++) mu += x[i];
    mu /= 64;
    for (int i = 0; i < 64; i++) { double d = x[i] - mu; sd += d * d; }
    sd = sqrt(sd / 64);
    double sds = sd > 1e-9 ? sd : 1e-9;
    int idx = 0;
    f[idx++] = mu; f[idx++] = sd;
    for (int k = 1; k <= 6; k++) {
        double c = 0, s = 0;
        for (int i = 0; i < 64; i++) {
            double a = 2 * PI * k * i / 64;
            c += x[i] * cos(a); s += x[i] * sin(a);
        }
        f[idx++] = log1p(2 * hypot(c, s) / 64);
    }
    double P1[8], P2[8];
    for (int k = 1; k <= 8; k++) {
        double c1 = 0, s1 = 0, c2 = 0, s2 = 0;
        for (int i = 0; i < 32; i++) {
            double a = 2 * PI * k * i / 32;
            c1 += x[i] * cos(a); s1 += x[i] * sin(a);
            c2 += x[32 + i] * cos(a); s2 += x[32 + i] * sin(a);
        }
        P1[k - 1] = c1 * c1 + s1 * s1;
        P2[k - 1] = c2 * c2 + s2 * s2;
    }
    for (int k = 0; k < 8; k++) f[idx++] = (P2[k] - P1[k]) / (P1[k] + P2[k] + 1e-9);
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    f[idx++] = (m2 - m1) / 32 / sds;
    double maxr = 0;
    for (int i = 1; i < 63; i++) {
        double r = fabs(x[i] - (x[i - 1] + x[i + 1]) / 2);
        if (r > maxr) maxr = r;
    }
    f[idx++] = maxr / sds; f[idx++] = maxr;
    int bk = 1; double bp = -1, bc = 0, bs = 0;
    for (int k = 1; k <= 8; k++) {
        double c = 0, s = 0;
        for (int i = 0; i < 64; i++) {
            double a = 2 * PI * k * i / 64;
            c += x[i] * cos(a); s += x[i] * sin(a);
        }
        double p = c * c + s * s;
        if (p > bp) { bp = p; bk = k; bc = c; bs = s; }
    }
    double a = 2 * bc / 64, b = 2 * bs / 64;
    double rs = 0, rmax = 0;
    for (int i = 0; i < 64; i++) {
        double ang = 2 * PI * bk * i / 64;
        double r = x[i] - (a * cos(ang) + b * sin(ang));
        rs += r * r;
        if (fabs(r) > rmax) rmax = fabs(r);
    }
    f[idx++] = sqrt(rs / 64); f[idx++] = rmax / sds;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53504531) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 1024 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sdv = mu + F;
    const float *W1 = sdv + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    double *hid = malloc(sizeof(double) * H);
    float *s = malloc(sizeof(float) * C);
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, fv);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) {
                double z = (double)(float)fv[j];
                a += (z - (double)mu[j]) / (double)sdv[j] * W1[(long)j * H + u];
            }
            hid[u] = a > 0 ? a : 0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += (float)(hid[u] * W2[(long)u * C + c]);
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```