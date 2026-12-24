```hypothesis
Family: label-anofeat — logistic regression on engineered anomaly features (window mean/std/MAD,
median-of-5 residual max/min/count, half-window mean shift, first-half vs second-half diff energy,
max |diff|, range) computed deterministically from the 64 bytes.
Why: the three anomaly types (spike, level shift, frequency change) each leave a clean signature in
exactly these statistics, so a 13-dimensional linear model should separate them far better than a
per-byte table model that must learn them from raw bytes; features are cheap (one sort of 5) so cost
per item stays comparable to or below label-linear.
Result showing it does not: dev accuracy at or below the label-linear score (or below majority 89.5%)
would refute the hypothesis; a matched-accuracy result with clearly lower ns/item is a partial win.
```

```python
"""label-anofeat: logistic regression over engineered anomaly features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Features (float64, computed identically in infer.c): decoded values v=(byte-127.5)*8/255;
first differences d; residual r_j = v_j - median(v over clipped window j-2..j+2).
13 features: mean(v), std(v), mean|r|, max|r|, max r, max(-r), mean(v[32:])-mean(v[:32]),
std(d), mean|d| first 31, mean|d| last 31, max|d|, count(|r| > 2.5*std(v)), max(v)-min(v).
Standardized on train, full-batch Adam logistic (zeros init, L2 1e-3), 4000 steps, lr 0.05.
Weights: int32 magic 0x31464E41 ("ANF1"), F, C, pad; float32 mu[F], inv_sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464E41
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, L = v.shape
    d = np.diff(v, axis=1)                      # (n, L-1)
    r = np.empty_like(v)
    half = (L - 1) // 2
    for j in range(L):
        lo, hi = max(0, j - 2), min(L, j + 3)
        w = np.sort(v[:, lo:hi], axis=1)
        m = w.shape[1]
        med = w[:, m // 2] if m % 2 else 0.5 * (w[:, m // 2 - 1] + w[:, m // 2])
        r[:, j] = v[:, j] - med
    sd_v = v.std(axis=1, keepdims=True) + 1e-9
    F = np.column_stack([
        v.mean(axis=1),
        v.std(axis=1),
        np.abs(r).mean(axis=1),
        np.abs(r).max(axis=1),
        r.max(axis=1),
        (-r).max(axis=1),
        v[:, L // 2:].mean(axis=1) - v[:, :L // 2].mean(axis=1),
        d.std(axis=1),
        np.abs(d[:, :half]).mean(axis=1),
        np.abs(d[:, half + 1:]).mean(axis=1),
        np.abs(d).max(axis=1),
        (np.abs(r) > 2.5 * sd_v).sum(axis=1).astype(np.float64),
        v.max(axis=1) - v.min(axis=1),
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fm = features(X)
    n, F = Fm.shape
    mu = Fm.mean(axis=0)
    sd = Fm.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Fm - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mw, vw = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mw = 0.9 * mw + 0.1 * gW
        vw = 0.999 * vw + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads N records of d bytes (d must be 64 for this family; features assume it), computes the same
 * 13 features as train.py in double precision, standardizes, scores per class, writes the argmax
 * class byte per record. Weights: magic 0x31464E41, F, C, pad; f32 mu[F], sd[F], W[F][C], b[C]. */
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

#define L 64
#define NF 13

static void features(const unsigned char *xb, double *f) {
    double v[L], d[L - 1], r[L];
    for (int j = 0; j < L; j++) v[j] = ((double)xb[j] - 127.5) * (8.0 / 255.0);
    for (int j = 0; j < L - 1; j++) d[j] = v[j + 1] - v[j];
    for (int j = 0; j < L; j++) {
        int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 3 > L ? L : j + 3, m = hi - lo;
        double w[5];
        for (int i = 0; i < m; i++) w[i] = v[lo + i];
        for (int a = 1; a < m; a++) {
            double t = w[a]; int b = a - 1;
            while (b >= 0 && w[b] > t) { w[b + 1] = w[b]; b--; }
            w[b + 1] = t;
        }
        double med = (m & 1) ? w[m / 2] : 0.5 * (w[m / 2 - 1] + w[m / 2]);
        r[j] = v[j] - med;
    }
    int half = (L - 1) / 2;
    double mean = 0, m2 = 0, mad = 0, rabsmax = 0, rmax = -1e300, nrmax = -1e300;
    double m1h = 0, m2h = 0, dss = 0, dabs1 = 0, dabs2 = 0, dabsmax = 0, vmin = 1e300, vmax = -1e300, cnt = 0;
    for (int j = 0; j < L; j++) {
        mean += v[j]; m2 += v[j] * v[j];
        mad += fabs(r[j]);
        if (fabs(r[j]) > rabsmax) rabsmax = fabs(r[j]);
        if (r[j] > rmax) rmax = r[j];
        if (-r[j] > nrmax) nrmax = -r[j];
        if (v[j] < vmin) vmin = v[j];
        if (v[j] > vmax) vmax = v[j];
        m1h += (j < L / 2) ? v[j] : 0.0;
        m2h += (j >= L / 2) ? v[j] : 0.0;
    }
    mean /= L;
    double sd = sqrt(m2 / L - mean * mean);
    double dmean = 0;
    for (int j = 0; j < L - 1; j++) { dmean += d[j]; dss += d[j] * d[j]; }
    dmean /= (L - 1);
    double dsd = sqrt(dss / (L - 1) - dmean * dmean);
    for (int j = 0; j < half; j++) {
        dabs1 += fabs(d[j]);
        if (fabs(d[j]) > dabsmax) dabsmax = fabs(d[j]);
    }
    dabs1 /= half;
    for (int j = half + 1; j < L - 1; j++) {
        dabs2 += fabs(d[j]);
        if (fabs(d[j]) > dabsmax) dabsmax = fabs(d[j]);
    }
    dabs2 /= (L - 1 - half - 1);
    for (int j = 0; j < L; j++) if (fabs(r[j]) > 2.5 * sd) cnt += 1.0;
    f[0] = mean;
    f[1] = sd;
    f[2] = mad / L;
    f[3] = rabsmax;
    f[4] = rmax;
    f[5] = nrmax;
    f[6] = m2h / (L - L / 2) - m1h / (L / 2);
    f[7] = dsd;
    f[8] = dabs1;
    f[9] = dabs2;
    f[10] = dabsmax;
    f[11] = cnt;
    f[12] = vmax - vmin;
}

static void put_rec(FILE *fp, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                          (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(h, 1, 4, fp); fwrite(r, 1, k, fp);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != NF || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F + F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[NF], z[NF], sc[256];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        features(xi, feat);
        for (int j = 0; j < F; j++) z[j] = (feat[j] - (double)mu[j]) * ((double)sd[j] != 0.0f ? 1.0 / (double)sd[j] : 1.0);
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int j = 0; j < F; j++) s += z[j] * (double)W[(long)j * C + c];
            sc[c] = s;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = c;
        out1 = (unsigned char)best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```