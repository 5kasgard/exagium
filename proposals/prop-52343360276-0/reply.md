```hypothesis
Family: "sigstat-mlp" — a statistical signal-features model for anomaly windows. Each 64-sample byte window is
decoded to signal units, then reduced to 23 fixed features: robust location/spread (mean, sd, MAD, max deviation),
first/second-difference statistics and spike counts (catches injected ±8sd spikes), left/right half-means and a
fitted linear slope with residual sd (catches +6sd level shifts), and normalized DFT powers at k=1..6 plus
P2/P1, P3/P1 ratios (catches frequency changes). A small ReLU MLP (16 hidden units) trained with Adam on the
z-scored features classifies the window. Sinusoid anomalies are exactly outliers in these low-dimensional
statistics, so this should beat label-linear's per-byte table (which must learn the same shape pixel-by-pixel)
at far lower inference cost (~a few hundred flops/item, no 64x256 tables). Failure mode: if the dev accuracy
does not beat the label-linear baseline, the feature set is missing the anomaly signature and the family fails.
```
```python
"""sigstat-mlp: statistical signal features + small MLP for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Decode bytes to signal units v = b*8/255 - 4, compute 23 features (see feats()), z-score them with the
training mean/sd, train a one-hidden-layer ReLU MLP (Adam, minibatch 64). Weights file:
int32 magic 0x31465341, d, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C].
Feature order (index): 0 mean, 1 sd, 2 min, 3 max, 4 mean|d1|, 5 max|d1|, 6 mean d1, 7 max|d2|,
8 count(|d1|>3), 9 left-half mean, 10 right-half mean, 11 linear slope, 12 residual sd after detrend,
13..18 DFT power P1..P6, 19 P2/(P1+1e-9), 20 P3/(P1+1e-9), 21 MAD, 22 max |dev from mean|.
infer.c recomputes the same features from the raw bytes in double precision."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 3e-3, 1e-4, 64, 400000, 150
MAGIC, D, F, EPS = 0x31465341, 64, 23, 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):
    """v: float64 (n, 64) decoded signals -> float64 (n, F) features."""
    n = v.shape[0]
    mean = v.mean(axis=1)
    dev = v - mean[:, None]
    sd = np.sqrt((dev ** 2).mean(axis=1))
    mad = np.abs(dev).mean(axis=1)
    mx = np.abs(dev).max(axis=1)
    d1 = np.diff(v, axis=1)               # (n, 63)
    d2 = np.diff(v, 2, axis=1)            # (n, 62)
    a1 = np.abs(d1).mean(axis=1)
    x1 = np.abs(d1).max(axis=1)
    m1 = d1.mean(axis=1)
    x2 = np.abs(d2).max(axis=1)
    cnt = (np.abs(d1) > 3.0).sum(axis=1).astype(np.float64)
    left = v[:, :32].mean(axis=1)
    right = v[:, 32:].mean(axis=1)
    t = np.arange(D, dtype=np.float64) / 63.0 * 2.0 - 1.0
    slope = (dev @ t) / (t @ t)
    resid = dev - np.outer(slope, t)
    rsd = np.sqrt((resid ** 2).mean(axis=1))
    i = np.arange(D, dtype=np.float64)
    P = np.zeros((n, 7), dtype=np.float64)
    for k in range(1, 7):
        c = np.cos(2.0 * math.pi * k * i / 64.0)
        s = np.sin(2.0 * math.pi * k * i / 64.0)
        P[:, k] = (v @ c) ** 2 + (v @ s) ** 2
    cols = [mean, sd, v.min(axis=1), v.max(axis=1), a1, x1, m1, x2, cnt, left, right, slope, rsd]
    cols += [P[:, k] for k in range(1, 7)]
    cols += [P[:, 2] / (P[:, 1] + 1e-9), P[:, 3] / (P[:, 1] + 1e-9), mad, mx]
    return np.column_stack(cols)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    A = feats(v)                                   # (n, F)
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    Z = ((A - mu) / (sd + EPS)).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                Pm = np.exp(S)
                Pm /= Pm.sum(axis=1, keepdims=True)
                Pm[np.arange(len(yy)), yy] -= 1.0
                return (Pm / len(yy)).astype(np.float32)
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, D, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* sigstat-mlp: ./infer weights.bin in.rec N
 * Reads N records of d bytes each (d must be 64), recomputes the 23 statistical features in double,
 * z-scores them, runs the ReLU MLP, writes N one-byte class records (4-byte LE length + byte).
 * Weights format (see train.py): int32 magic,d,F,H,C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define D 64
#define FMAX 32

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static void features(const unsigned char *xb, double *f) {
    double v[D], dev[D], d1[D - 1], d2[D - 2], P[7];
    for (int i = 0; i < D; i++) v[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < D; i++) mean += v[i];
    mean /= D;
    double sd = 0.0, mad = 0.0, mx = 0.0, mn = v[0], mvx = v[0];
    for (int i = 0; i < D; i++) {
        dev[i] = v[i] - mean;
        sd += dev[i] * dev[i];
        mad += fabs(dev[i]);
        if (fabs(dev[i]) > mx) mx = fabs(dev[i]);
        if (v[i] < mn) mn = v[i];
        if (v[i] > mvx) mvx = v[i];
    }
    sd = sqrt(sd / D); mad /= D;
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double m1 = 0.0, a1 = 0.0, x1 = 0.0, cnt = 0.0, x2 = 0.0;
    for (int i = 0; i < D - 1; i++) {
        m1 += d1[i]; a1 += fabs(d1[i]);
        if (fabs(d1[i]) > x1) x1 = fabs(d1[i]);
        if (fabs(d1[i]) > 3.0) cnt += 1.0;
    }
    m1 /= (D - 1); a1 /= (D - 1);
    for (int i = 0; i < D - 2; i++) if (fabs(d2[i]) > x2) x2 = fabs(d2[i]);
    double left = 0.0, right = 0.0;
    for (int i = 0; i < D / 2; i++) { left += v[i]; right += v[i + D / 2]; }
    left /= (D / 2); right /= (D / 2);
    double st = 0.0, sdt = 0.0, rsd = 0.0;
    for (int i = 0; i < D; i++) {
        double t = 2.0 * (double)i / 63.0 - 1.0;
        st += t * t; sdt += dev[i] * t;
    }
    double slope = sdt / st;
    for (int i = 0; i < D; i++) {
        double t = 2.0 * (double)i / 63.0 - 1.0;
        double r = dev[i] - slope * t;
        rsd += r * r;
    }
    rsd = sqrt(rsd / D);
    P[0] = 0.0;
    for (int k = 1; k <= 6; k++) {
        double c = 0.0, s = 0.0;
        for (int i = 0; i < D; i++) {
            double ph = 2.0 * M_PI * (double)k * (double)i / 64.0;
            c += v[i] * cos(ph); s += v[i] * sin(ph);
        }
        P[k] = c * c + s * s;
    }
    f[0] = mean; f[1] = sd; f[2] = mn; f[3] = mvx;
    f[4] = a1; f[5] = x1; f[6] = m1; f[7] = x2; f[8] = cnt;
    f[9] = left; f[10] = right; f[11] = slope; f[12] = rsd;
    for (int k = 1; k <= 6; k++) f[12 + k] = P[k];
    f[19] = P[2] / (P[1] + 1e-9);
    f[20] = P[3] / (P[1] + 1e-9);
    f[21] = mad; f[22] = mx;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, H, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (magic != 0x31465341 || d != D || F < 1 || F > FMAX || C < 1 || C > 256 || H < 1 || H > 4096) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 20 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[FMAX];
    float *hbuf = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    if (!hbuf || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += (f[j] - (double)mu[j]) / ((double)sd[j] + 1e-6) * (double)W1[(long)j * H + u];
            hbuf[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hv = hbuf[u];
            if (hv != 0.0f) for (int c = 0; c < C; c++) s[c] += hv * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```