```hypothesis
Family: label-sigfeat — engineered time/spectral signal features (decoded byte values, residual from a 5-tap
moving-average smoother, first/second-difference robust statistics, sliding 8-vs-8 level-shift statistic,
8 harmonic amplitudes, half-window spectral-shape difference, spread features) fed to a small ReLU MLP
(24 hidden) trained with Adam. Unlike label-linear (a per-byte lookup linear model), this exposes
translation-tolerant anomaly evidence: spikes appear in second-difference outlier counts, level shifts in the
sliding-window mean jump, and frequency changes in the half-vs-half spectrum difference — features a raw-byte
linear model must approximate with many position-specific weights. Trained on labels only from train.in
(hyperparameters fixed a priori, no dev peeking). If it fails to beat label-linear on dev accuracy at similar
cost, the hypothesis (that these handcrafted statistics carry more signal than per-byte linear weights) is
refuted and the family should be dropped.
```

```python
"""label-sigfeat: engineered signal features + small ReLU MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process)
Features (decoded y = x/255*8-4, per window of d bytes; F = d + 25):
  y[0..d-1]; residual r=y-MA5(y): std, max|r|, cnt(|r|>2), cnt(|r|>4sd); diffs: mean/max|d1|, mean/max|d2|,
  sd(d2), cnt(|d2|>4sd), cnt(d2>1.5), cnt(d2<-1.5); level: max split |mean8 left-right|, half-mean diff;
  harmonics k=1..8 (2|DFT|/d); half-spectrum shape diff (k=1..6, halves of d/2); std(y), max-min.
Weights: int32 magic 0x53474631, d, F, H, C; float32 W1[F][H], b1[H], W2[H][C], b2[C] (standardization folded in)."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, MAX_EPOCHS = 1, 24, 3e-3, 1e-4, 64, 100
MAGIC = 0x53474631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = y.shape
    cols = [y]
    pad = np.pad(y, ((0, 0), (2, 2)), mode="edge")
    ma = sum(pad[:, i:i + d] for i in range(5)) / 5.0
    r = y - ma
    s = r.std(axis=1, keepdims=True)
    cols += [s, np.abs(r).max(1, keepdims=True),
             (np.abs(r) > 2.0).sum(1, keepdims=True).astype(np.float64),
             (np.abs(r) > 4 * s + 1e-9).sum(1, keepdims=True).astype(np.float64)]
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    s2 = d2.std(1, keepdims=True)
    cols += [np.abs(d1).mean(1, keepdims=True), np.abs(d1).max(1, keepdims=True),
             np.abs(d2).mean(1, keepdims=True), np.abs(d2).max(1, keepdims=True), s2,
             (np.abs(d2) > 4 * s2 + 1e-9).sum(1, keepdims=True).astype(np.float64),
             (d2 > 1.5).sum(1, keepdims=True).astype(np.float64),
             (d2 < -1.5).sum(1, keepdims=True).astype(np.float64)]
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(y, axis=1)], axis=1)
    m8 = (c[:, 8:] - c[:, :-8]) / 8.0
    m = m8.shape[1]
    L = np.abs(m8[:, 8:] - m8[:, :m - 8]).max(1, keepdims=True)
    cols += [L, y[:, :d // 2].mean(1, keepdims=True) - y[:, d // 2:].mean(1, keepdims=True)]
    yc = y - y.mean(1, keepdims=True)
    j = np.arange(d)
    for k in range(1, 9):
        ang = -2 * np.pi * k * j / d
        re, im = yc @ np.cos(ang), yc @ np.sin(ang)
        cols.append((2 * np.hypot(re, im) / d)[:, None])
    half = d // 2
    jh = np.arange(half)
    mags = []
    for sl in (slice(0, half), slice(half, d)):
        yh = y[:, sl]
        yh = yh - yh.mean(1, keepdims=True)
        row = []
        for k in range(1, 7):
            ang = -2 * np.pi * k * jh / half
            row.append(2 * np.hypot(yh @ np.cos(ang), yh @ np.sin(ang)) / half)
        mags.append(np.stack(row, axis=1))
    cols.append(np.abs(mags[0] - mags[1]).sum(1, keepdims=True))
    cols += [y.std(1, keepdims=True), (y.max(1) - y.min(1))[:, None]]
    return np.concatenate(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    F = features(X[:1]).shape[1]
    assert F == d + 25
    rng = np.random.default_rng(SEED)
    Fv = features(X)
    mu, sd = Fv.mean(0), Fv.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = ((Fv - mu) / sd).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(600000 / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W1f = (W1 / sd[:, None].astype(np.float32)).astype(np.float32)
    b1f = (b1 - (mu / sd).astype(np.float32) @ W1).astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, F, H) + b""  # C filled below
    out = struct.pack("<5i", MAGIC, d, F, H, C)
    out += W1f.astype("<f4").tobytes() + b1f.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat inference: ./infer weights.bin in.rec N
 * Recomputes the engineered features (see train.py) per record, then a small ReLU MLP; writes one class byte.
 * Weights: int32 magic 0x53474631, d, F, H, C; float32 W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x53474631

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

static int d, F, Hn, C;

static void compute_feats(const unsigned char *x, double *f) {
    double *y = malloc(sizeof(double) * d);
    double *r = malloc(sizeof(double) * d);
    double *d1 = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *d2 = malloc(sizeof(double) * (d > 2 ? d - 2 : 1));
    double *m8 = malloc(sizeof(double) * (d >= 8 ? d - 7 : 1));
    double *yh = malloc(sizeof(double) * d);
    for (int j = 0; j < d; j++) y[j] = (double)x[j] / 255.0 * 8.0 - 4.0;
    int p = 0;
    for (int j = 0; j < d; j++) f[p++] = y[j];
    /* residual vs 5-tap moving average, edges clamped */
    double sr = 0.0, mar = 0.0, cnt2 = 0, cnt4 = 0;
    for (int j = 0; j < d; j++) {
        double s = 0;
        for (int o = -2; o <= 2; o++) {
            int q = j + o; if (q < 0) q = 0; if (q > d - 1) q = d - 1;
            s += y[q];
        }
        r[j] = y[j] - s / 5.0;
        sr += r[j];
    }
    sr /= d;
    double vr = 0, mxr = 0;
    for (int j = 0; j < d; j++) {
        double c = r[j] - sr; vr += c * c;
        double a = fabs(r[j]); if (a > mxr) mxr = a;
        if (a > 2.0) cnt2++;
    }
    vr = sqrt(vr / d);
    for (int j = 0; j < d; j++) if (fabs(r[j]) > 4 * vr + 1e-9) cnt4++;
    f[p++] = vr; f[p++] = mxr; f[p++] = cnt2; f[p++] = cnt4;
    /* first / second differences */
    int nd1 = d - 1, nd2 = d - 2;
    for (int j = 0; j < nd1; j++) d1[j] = y[j + 1] - y[j];
    for (int j = 0; j < nd2; j++) d2[j] = y[j + 2] - 2 * y[j + 1] + y[j];
    double m1 = 0, x1 = 0, m2 = 0, x2 = 0, s22 = 0;
    double c2o = 0, c2p = 0, c2m = 0;
    for (int j = 0; j < nd1; j++) { double a = fabs(d1[j]); m1 += a; if (a > x1) x1 = a; }
    m1 /= nd1;
    for (int j = 0; j < nd2; j++) { double a = fabs(d2[j]); m2 += a; if (a > x2) x2 = a; }
    m2 /= nd2;
    for (int j = 0; j < nd2; j++) { double c = d2[j] - m2; s22 += c * c; }
    s22 = sqrt(s22 / nd2);
    for (int j = 0; j < nd2; j++) {
        if (fabs(d2[j]) > 4 * s22 + 1e-9) c2o++;
        if (d2[j] > 1.5) c2p++;
        if (d2[j] < -1.5) c2m++;
    }
    f[p++] = m1; f[p++] = x1; f[p++] = m2; f[p++] = x2; f[p++] = s22;
    f[p++] = c2o; f[p++] = c2p; f[p++] = c2m;
    /* sliding 8-vs-8 level shift */
    double my = 0;
    for (int j = 0; j < d; j++) my += y[j];
    my /= d;
    int nm = d - 7;
    for (int s = 0; s < nm; s++) {
        double sm = 0;
        for (int j = s; j < s + 8; j++) sm += y[j];
        m8[s] = sm / 8.0;
    }
    double Lv = 0;
    for (int s = 8; s < nm; s++) {
        double a = fabs(m8[s] - m8[s - 8]);
        if (a > Lv) Lv = a;
    }
    f[p++] = Lv;
    double ml = 0, mr = 0;
    for (int j = 0; j < d / 2; j++) ml += y[j];
    for (int j = d / 2; j < d; j++) mr += y[j];
    ml /= d / 2; mr /= d - d / 2;
    f[p++] = ml - mr;
    /* full-window harmonics k=1..8 */
    for (int j = 0; j < d; j++) yh[j] = y[j] - my;
    for (int k = 1; k <= 8; k++) {
        double re = 0, im = 0;
        for (int j = 0; j < d; j++) {
            double a = -2.0 * M_PI * k * j / d;
            re += yh[j] * cos(a); im += yh[j] * sin(a);
        }
        f[p++] = 2.0 * sqrt(re * re + im * im) / d;
    }
    /* half-spectrum shape difference, k=1..6 */
    int hf = d / 2;
    double mag[2][6];
    for (int half = 0; half < 2; half++) {
        int off = half * hf;
        double mh = 0;
        for (int j = 0; j < hf; j++) mh += y[off + j];
        mh /= hf;
        for (int j = 0; j < hf; j++) yh[j] = y[off + j] - mh;
        for (int k = 1; k <= 6; k++) {
            double re = 0, im = 0;
            for (int j = 0; j < hf; j++) {
                double a = -2.0 * M_PI * k * j / hf;
                re += yh[j] * cos(a); im += yh[j] * sin(a);
            }
            mag[half][k - 1] = 2.0 * sqrt(re * re + im * im) / hf;
        }
    }
    double sdh = 0;
    for (int k = 0; k < 6; k++) sdh += fabs(mag[0][k] - mag[1][k]);
    f[p++] = sdh;
    double vy = 0, mn = y[0], mx = y[0];
    for (int j = 0; j < d; j++) {
        double c = y[j] - my; vy += c * c;
        if (y[j] < mn) mn = y[j];
        if (y[j] > mx) mx = y[j];
    }
    f[p++] = sqrt(vy / d); f[p++] = mx - mn;
    free(y); free(r); free(d1); free(d2); free(m8); free(yh);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, &MAGIC, 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb + 4, 16);
    d = hd[0]; F = hd[1]; Hn = hd[2]; C = hd[3];
    if (d < 16 || d % 2 != 0 || C < 1 || C > 256 || F != d + 25 || Hn < 1 ||
        nw != 20 + 4L * ((long)F * Hn + Hn + (long)Hn * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(wb + 20), *b1 = W1 + (long)F * Hn;
    const float *W2 = b1 + Hn, *b2 = W2 + (long)Hn * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    float *acc = malloc(sizeof(float) * Hn), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feats(xi, f);
        for (int h = 0; h < Hn; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += f[j] * W1[(long)j * Hn + h];
            acc[h] = (float)(a > 0.0 ? a : 0.0);
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int h = 0; h < Hn; h++) s += acc[h] * W2[(long)h * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```