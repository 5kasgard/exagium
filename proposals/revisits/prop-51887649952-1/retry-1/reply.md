```hypothesis
Family: label-statfeat-logreg — hand-crafted time-series feature extraction (mean/spread/extrema, max jump, rolling-mean deviation, level-shift difference, slope, residual spread, DFT band-energy ratios and peakiness) plus squares, fed to multinomial logistic regression (Adam, deterministic).
Why it should do well: the three injected anomaly types (point spike, level shift, frequency change) map directly onto max-jump / rolling-mean-deviation, half-window mean difference, and spectral-ratio features, so a linear model over 34 features needs far less capacity than a 64×256 raw-byte table that must discover temporal structure one byte at a time. Feature computation is ~2k trig ops per item, cheaper in inference than a 64×256×2 table walk.
Falsification: if dev accuracy is at or below label-linear's (i.e., the engineered features miss the anomaly signatures or overfit noise), or per-item cost exceeds label-linear without an accuracy gain, the family fails.
```

```python
"""Feature-stat logistic family for fixed-size byte label tasks (anomaly windows).
Hand-crafted time-series features (level, spread, extrema, max jump, rolling-mean
deviation, half-window shift, slope, residual spread, DFT band energy ratios,
peakiness) plus their squares, then multinomial logistic regression trained with
full-batch Adam (deterministic, seed 1, single process, stdlib + numpy only).
Weights: int32 magic 0x31534654 ('TFS1'), Fb (base features; total = 2*Fb), C;
float32 mu[Fb*2], sd[Fb*2], W[(2*Fb)][C], b[C].
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-3, 600


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def base_features(x):
    """x: float64 (n, d) decoded samples -> (n, Fb) base features."""
    n, d = x.shape
    d1 = np.diff(x, axis=1)
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    S = (tc * tc).sum()
    slope = ((x - x.mean(1, keepdims=True)) * tc[None, :]).sum(1) / S
    resid = x - x.mean(1, keepdims=True) - slope[:, None] * tc[None, :]
    cs = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    rm = (cs[:, 8:] - cs[:, :-8]) / 8.0          # rm[:, i] = mean x[i..i+7]
    drm = np.abs(np.diff(rm, axis=1)).max(1)
    dev = np.abs(x[:, 7:] - rm).max(1)           # max deviation from trailing 8-mean
    d2 = x[:, :-2] - 2 * x[:, 1:-1] + x[:, 2:]
    kk = np.arange(1, d // 2)[:, None]
    jj = np.arange(d)[None, :]
    ang = 2.0 * np.pi * kk * jj / d
    P = (x @ np.cos(ang).T) ** 2 + (x @ np.sin(ang).T) ** 2
    e1, e2, e3 = P[:, :4].sum(1), P[:, 4:16].sum(1), P[:, 16:].sum(1)
    tot = e1 + e2 + e3
    return np.column_stack([
        x.mean(1), x.std(1), x.min(1), x.max(1),
        np.abs(d1).max(1), np.abs(d1).mean(1),
        x[:, d // 2:].mean(1) - x[:, :d // 2].mean(1),
        drm, dev,
        np.abs(d2).mean(1), np.abs(d2).max(1),
        slope, resid.std(1),
        np.log((e2 + 1e-9) / (e1 + 1e-9)),
        np.log((e3 + 1e-9) / (e1 + 1e-9)),
        np.log((tot + 1e-9) / (d * x.var(1) + 1e-9)),
        P.max(1) / (tot + 1e-9),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    B = base_features(x)
    Fb = B.shape[1]
    Z = np.hstack([B, B * B])                    # (n, 2*Fb)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    rng = np.random.default_rng(SEED)
    W = rng.normal(0.0, 0.01, (Z.shape[1], C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(y)
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x31534654, Fb, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-stat logistic family: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py in double precision, standardizes,
 * squares, applies linear logistic weights, argmax (first max wins).
 * Weights: int32 magic 0x31534654, Fb, C; float32 mu[2Fb], sd[2Fb], W[2Fb][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FB 17
#define FT (2 * FB)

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

static void features(const unsigned char *xb, int d, double *B) {
    double x[512], rm[512];
    int i, j, k;
    if (d > 512) d = 512;
    for (j = 0; j < d; j++) x[j] = xb[j] * (8.0 / 255.0) - 4.0;
    double mean = 0.0, mn = x[0], mx = x[0];
    for (j = 0; j < d; j++) { mean += x[j]; if (x[j] < mn) mn = x[j]; if (x[j] > mx) mx = x[j]; }
    mean /= d;
    double var = 0.0;
    for (j = 0; j < d; j++) { double e = x[j] - mean; var += e * e; }
    var /= d;
    double sd = sqrt(var);
    double mjd = 0.0, mab1 = 0.0;
    for (j = 1; j < d; j++) {
        double a = fabs(x[j] - x[j - 1]);
        if (a > mjd) mjd = a;
        mab1 += a;
    }
    mab1 /= (d - 1);
    double mh = 0.0, fh = 0.0;
    for (j = 0; j < d / 2; j++) fh += x[j];
    for (; j < d; j++) mh += x[j];
    double shift = mh / (d - d / 2) - fh / (d / 2);
    /* rolling 8-mean, rm[i] = mean x[i..i+7], i = 0..d-8 */
    int nrm = d - 8 + 1;
    double rs = 0.0;
    for (j = 0; j < 8; j++) rs += x[j];
    rm[0] = rs / 8.0;
    for (i = 1; i < nrm; i++) { rs += x[i + 7] - x[i - 1]; rm[i] = rs / 8.0; }
    double drm = 0.0, dev = 0.0;
    for (i = 0; i + 1 < nrm; i++) { double a = fabs(rm[i + 1] - rm[i]); if (a > drm) drm = a; }
    for (i = 7; i < d; i++) { double a = fabs(x[i] - rm[i - 7]); if (a > dev) dev = a; }
    double mab2 = 0.0, mjd2 = 0.0;
    for (j = 1; j + 1 < d; j++) {
        double a = fabs(x[j - 1] - 2 * x[j] + x[j + 1]);
        mab2 += a;
        if (a > mjd2) mjd2 = a;
    }
    mab2 /= (d - 2);
    double tc = (d - 1) / 2.0, S = 0.0, dot = 0.0;
    for (j = 0; j < d; j++) { double t = j - tc; S += t * t; dot += t * (x[j] - mean); }
    double slope = dot / S;
    double rss = 0.0;
    for (j = 0; j < d; j++) { double e = x[j] - mean - slope * (j - tc); rss += e * e; }
    double rsd = sqrt(rss / d);
    /* DFT power, k = 1..d/2-1 */
    double e1 = 0, e2 = 0, e3 = 0, pmx = 0;
    for (k = 1; k < d / 2; k++) {
        double re = 0, im = 0;
        for (j = 0; j < d; j++) {
            double ang = 2.0 * M_PI * k * j / d;
            re += x[j] * cos(ang);
            im += x[j] * sin(ang);
        }
        double p = re * re + im * im;
        if (k <= 4) e1 += p;
        else if (k <= 16) e2 += p;
        else e3 += p;
        if (p > pmx) pmx = p;
    }
    double tot = e1 + e2 + e3;
    B[0] = mean; B[1] = sd; B[2] = mn; B[3] = mx;
    B[4] = mjd; B[5] = mab1; B[6] = shift;
    B[7] = drm; B[8] = dev;
    B[9] = mab2; B[10] = mjd2;
    B[11] = slope; B[12] = rsd;
    B[13] = log((e2 + 1e-9) / (e1 + 1e-9));
    B[14] = log((e3 + 1e-9) / (e1 + 1e-9));
    B[15] = log((tot + 1e-9) / (d * var + 1e-9));
    B[16] = pmx / (tot + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31534654) { fprintf(stderr, "bad weights\n"); return 3; }
    int Fb = hd[1], C = hd[2];
    if (Fb != FB || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * FT + (long)FT * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + FT;
    const float *W = sd + FT;
    const float *b2 = W + (long)FT * C;
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;
    double B[FB], z[FT], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, 64, B);
        for (int f = 0; f < FB; f++) z[f] = (B[f] - mu[f]) / sd[f];
        for (int f = 0; f < FB; f++) z[FB + f] = z[f] * z[f];
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b2[c];
            for (int f = 0; f < FT; f++) sc += z[f] * W[(long)f * C + c];
            s[c] = sc;
            if (c > 0 && sc > s[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```