```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature linear model. Each 64-sample window is decoded back to
volts, then reduced to ~10 interpretable detectors: max deviation from the window median (injected spike),
max |1st/2nd difference| (spike), mean-of-halves shift and its absolute value (level shift), zero-crossing
counts per half and their difference (frequency change), and a high-frequency FFT energy ratio. A binary
logistic regression on class-weighted, standardized features is trained full-batch (Adam, fixed seed, fully
deterministic). Anomalies here are extreme (±8 sd spikes, +6 sd shifts), so these features should separate
classes far better than a linear model on raw z-scored bytes, while inference is ~10 cheap passes over 64
bytes — lower cost than any learned-table family. If dev accuracy does not beat label-linear (or cost per
item is not clearly lower at matched accuracy), the feature set is missing the discriminative signal and the
family fails.
```

```python
"""label-anofeat: hand-crafted anomaly features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, full batch)
Weights file: int32 magic 0x464F4E41 ('ANOF'), int32 k (n features), int32 C; float32 mu[k], inv_sd[k],
W[C][k], b[C]. Feature definitions duplicated in infer.c."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 400, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    """V: (n,64) float64 decoded windows -> (n,k) features."""
    med = np.median(V, axis=1)
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    m1, m2 = V[:, :32].mean(1), V[:, 32:].mean(1)
    shift = m2 - m1
    zc1 = (V[:, 1:32] * V[:, :31] < 0).sum(1)
    zc2 = (V[:, 33:] * V[:, 32:63] < 0).sum(1)
    sp = np.abs(np.fft.rfft(V, axis=1)) ** 2
    hi = sp[:, 6:].sum(1)
    tot = sp.sum(1) + 1e-12
    cols = [
        np.abs(V - med[:, None]).max(1),          # spike: dev from median
        np.abs(d2).max(1),                        # spike: curvature
        np.abs(d1).max(1),                        # spike: jump
        np.abs(V - med[:, None]).max(1) / (1e-9 + np.abs(V - med[:, None]).mean(1)),  # isolated spike
        shift,                                    # level shift (signed)
        np.abs(shift),                            # level shift
        V[:, :32].std(1) - V[:, 32:].std(1),      # level shift via within-half spread
        zc1 - zc2,                                # frequency change
        (zc1 + zc2).astype(np.float64),           # overall frequency
        hi / tot,                                 # high-frequency energy ratio
    ]
    return np.stack(cols, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = feats(V)
    n, k = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    cw = np.array([n / (2.0 * max(1, (y == c).sum())) for c in range(C)])
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, k), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    sw = cw[y]
    for t in range(1, EPOCHS + 1):
        s = Z @ W.T + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None] / n
        gW = G.T @ Z + L2 * W
        gb = G.sum(0)
        for (p, g, m, v) in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x464F4E41, k, C, 0)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — hand-crafted anomaly features + linear score.
 * Weights: magic 0x464F4E41, k, C, pad; float32 mu[k], inv_sd[k], W[C][k], b[C]. Output: 1 byte class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static int cmp_f(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static float medianf(float *a, int n) { /* sorts a copy in place; caller passes scratch */
    qsort(a, n, sizeof(float), cmp_f);
    return n & 1 ? a[n/2] : 0.5f * (a[n/2 - 1] + a[n/2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464F4E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (C != 2 || k < 1 || k > 1024 || nw != 16 + 4L * (2 * k + (long)C * k + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *isd = mu + k, *W = isd + k, *b = W + (long)C * k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v[D], d1[D-1], d2[D-2], sp[D/2+1], scratch[D];
    double feat[16];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, D); return 3; }
        for (int j = 0; j < D; j++) v[j] = (float)xi[j] / 255.0f * 8.0f - 4.0f;
        memcpy(scratch, v, sizeof v);
        float med = medianf(scratch, D);
        double mad = 0.0, maxdev = 0.0, maxd1 = 0.0, maxd2 = 0.0;
        for (int j = 0; j < D; j++) {
            double a = fabs(v[j] - med);
            if (a > maxdev) maxdev = a;
            mad += a;
        }
        mad /= D;
        for (int j = 0; j < D - 1; j++) d1[j] = v[j+1] - v[j];
        for (int j = 0; j < D - 1; j++) if (fabs(d1[j]) > maxd1) maxd1 = fabs(d1[j]);
        for (int j = 0; j < D - 2; j++) d2[j] = v[j+2] - 2.0f * v[j+1] + v[j];
        for (int j = 0; j < D - 2; j++) if (fabs(d2[j]) > maxd2) maxd2 = fabs(d2[j]);
        double m1 = 0, m2 = 0, s1 = 0, s2 = 0;
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; s1 += v[j] * v[j]; if (j && v[j-1] * v[j] < 0) zc1++; }
        for (int j = 32; j < D; j++) { m2 += v[j]; s2 += v[j] * v[j]; if (j > 32 && v[j-1] * v[j] < 0) zc2++; }
        m1 /= 32; m2 /= 32;
        double var1 = s1 / 32 - m1 * m1, var2 = s2 / 32 - m2 * m2;
        if (var1 < 0) var1 = 0;
        if (var2 < 0) var2 = 0;
        double shift = (double)m2 - m1;
        for (int f = 0; f <= D / 2; f++) sp[f] = 0.0f;
        for (int f = 0; f <= D / 2; f++) {
            double re = 0, im = 0, ang = 2.0 * M_PI * f / D;
            for (int j = 0; j < D; j++) { re += v[j] * cos(ang * j); im -= v[j] * sin(ang * j); }
            sp[f] = (float)(re * re + im * im);
        }
        double tot = 0, hi = 0;
        for (int f = 0; f <= D / 2; f++) { tot += sp[f]; if (f >= 6) hi += sp[f]; }
        if (tot < 1e-12) tot = 1e-12;
        double F[16];
        int kk = 0;
        F[kk++] = maxdev;
        F[kk++] = maxd2;
        F[kk++] = maxd1;
        F[kk++] = maxdev / (1e-9 + mad);
        F[kk++] = shift;
        F[kk++] = fabs(shift);
        F[kk++] = sqrt(var1) - sqrt(var2);
        F[kk++] = (double)(zc1 - zc2);
        F[kk++] = (double)(zc1 + zc2);
        F[kk++] = hi / tot;
        if (kk != k) { fprintf(stderr, "feature count mismatch: weights k=%d computed %d\n", k, kk); return 3; }
        double sc[2];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < k; j++) s += W[(long)c * k + j] * (F[j] - mu[j]) * isd[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```