```hypothesis
Family: feat-anomaly-logreg — fixed DSP feature extraction + linear logistic head. The three anomaly types are physically separable: a spike shows as a huge second-difference residual, a level shift as a first-half vs second-half mean difference, and a frequency change as a shift of spectral energy between Goertzel bins computed independently on each half. 20 hand-built features (means, spike statistic, per-half 8-bin Goertzel powers and their cross-half ratios/dominant-bin mismatch) fed to a 2-class logistic model trained full-batch with Adam (zeros init, no RNG) should reach ~0.97–0.98 dev, above label-linear's table-linear, at a few hundred instructions per item (all trig tables precomputed once, O(d) per item). Failure signature: if dev accuracy stays near the 0.905 majority floor or below ~0.96, the features do not capture the injected anomaly modes and the family is dead.
```

```python
"""feat-anomaly-logreg: DSP features + linear logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x41464F31, nf, C=2, 0; then float32 mu[nf], sd[nf], W[nf][2], b[2]."""
import json, struct, sys
import numpy as np

NF = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.atleast_2d(X)
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    F = np.empty((n, NF))
    F[:, 0] = v.mean(1)
    F[:, 1] = v[:, 32:].mean(1) - v[:, :32].mean(1)
    d = np.empty_like(v)
    d[:, 1:-1] = v[:, 1:-1] - 0.5 * (v[:, :-2] + v[:, 2:])
    d[:, 0] = v[:, 0] - v[:, 1]
    d[:, -1] = v[:, -1] - v[:, -2]
    F[:, 2] = np.abs(d).max(1)
    F[:, 3] = np.sqrt((d * d).mean(1))
    F[:, 4] = v.std(1)
    F[:, 5] = v.max(1) - v.min(1)
    j = np.arange(32)
    p = np.empty((n, 2, 8))
    for h in range(2):
        seg = v[:, h * 32:(h + 1) * 32]
        for k in range(1, 9):
            ang = 2.0 * np.pi * k * j / 32.0
            c = (seg * np.cos(ang)).sum(1)
            s = (seg * np.sin(ang)).sum(1)
            p[:, h, k - 1] = (c * c + s * s) / 32.0
    F[:, 6:14] = (p[:, 0] - p[:, 1]) / (p[:, 0] + p[:, 1] + 1e-6)
    e0 = p[:, 0].sum(1)
    e1 = p[:, 1].sum(1)
    F[:, 14] = (e0 - e1) / (e0 + e1 + 1e-6)
    k0 = p[:, 0].argmax(1)
    k1 = p[:, 1].argmax(1)
    F[:, 15] = (k0 != k1).astype(np.float64)
    eps = 1e-9
    F[:, 16] = np.log(p[:, 0, 0] + eps) - np.log(p[:, 0, 1] + eps)
    F[:, 17] = np.log(p[:, 1, 0] + eps) - np.log(p[:, 1, 1] + eps)
    F[:, 18] = F[:, 16] - F[:, 17]
    F[:, 19] = np.log(p[:, 0, 0] + eps) - np.log(e0 / 8.0 + eps)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    # class-weighted logistic regression, full-batch Adam, zeros init
    w = np.where(y == 1, 4.5, 1.0)
    w /= w.mean()
    W = np.zeros((NF, 2))
    b = np.zeros(2)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    lr, l2, t = 0.05, 1e-3, 0
    Yoh = np.stack([y == 0, y == 1], axis=1).astype(np.float64)
    for _ in range(4000):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Yoh) * w[:, None] / n
        gW = Z.T @ G + l2 * W
        gb = G.sum(0)
        t += 1
        for p_, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p_ -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41464F31, NF, 2, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-anomaly-logreg inference: ./infer weights.bin in.rec N
 * Recomputes the 20 DSP features per 64-byte window, z-scores, linear 2-class head.
 * Weights: int32 magic 0x41464F31, nf, C=2, 0; f32 mu[nf], sd[nf], W[nf][2], b[2]. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double ctab[8][32], stab[8][32];

static void feats(const unsigned char *xb, double *F, int nf) {
    double v[64], d[64];
    for (int i = 0; i < 64; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, m0 = 0, m1 = 0;
    for (int i = 0; i < 64; i++) mean += v[i];
    mean /= 64.0;
    for (int i = 0; i < 32; i++) { m0 += v[i]; m1 += v[32 + i]; }
    m0 /= 32.0; m1 /= 32.0;
    double var = 0, vmax = v[0], vmin = v[0], amax = 0, e2 = 0;
    d[0] = v[0] - v[1]; d[63] = v[63] - v[62];
    for (int i = 1; i < 63; i++) d[i] = v[i] - 0.5 * (v[i - 1] + v[i + 1]);
    for (int i = 0; i < 64; i++) {
        double dv = v[i] - mean;
        var += dv * dv;
        if (v[i] > vmax) vmax = v[i];
        if (v[i] < vmin) vmin = v[i];
        double ad = fabs(d[i]);
        if (ad > amax) amax = ad;
        e2 += d[i] * d[i];
    }
    double sd = sqrt(var / 64.0), drms = sqrt(e2 / 64.0);
    double p[2][8], e[2] = {0, 0};
    int kdom[2] = {0, 0};
    for (int h = 0; h < 2; h++) {
        for (int k = 0; k < 8; k++) {
            double c = 0, s = 0;
            for (int j = 0; j < 32; j++) {
                c += v[h * 32 + j] * ctab[k][j];
                s += v[h * 32 + j] * stab[k][j];
            }
            p[h][k] = (c * c + s * s) / 32.0;
            e[h] += p[h][k];
            if (p[h][k] > p[h][kdom[h]]) kdom[h] = k;
        }
    }
    int i = 0;
    F[i++] = mean; F[i++] = m1 - m0; F[i++] = amax; F[i++] = drms;
    F[i++] = sd; F[i++] = vmax - vmin;
    for (int k = 0; k < 8; k++)
        F[i++] = (p[0][k] - p[1][k]) / (p[0][k] + p[1][k] + 1e-6);
    F[i++] = (e[0] - e[1]) / (e[0] + e[1] + 1e-6);
    F[i++] = kdom[0] != kdom[1] ? 1.0 : 0.0;
    F[i++] = log(p[0][0] + 1e-9) - log(p[0][1] + 1e-9);
    F[i++] = log(p[1][0] + 1e-9) - log(p[1][1] + 1e-9);
    F[i++] = F[16] - F[17];
    F[i++] = log(p[0][0] + 1e-9) - log(e[0] / 8.0 + 1e-9);
    (void)nf; /* nf == 20 validated below */
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != 20 || C != 2 || nw != 16 + 4L * (nf + nf + nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    for (int k = 0; k < 8; k++)
        for (int j = 0; j < 32; j++) {
            double a = 2.0 * M_PI * (k + 1) * j / 32.0;
            ctab[k][j] = cos(a); stab[k][j] = sin(a);
        }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[20], z[20], sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, F, nf);
        for (int f = 0; f < nf; f++) z[f] = (F[f] - (double)mu[f]) / (double)sd[f];
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int f = 0; f < nf; f++) s += (double)W[(long)f * C + c] * z[f];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```