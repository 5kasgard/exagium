```hypothesis
Family: label-anofeat — a fixed feature extractor + L2 logistic regression tuned for injected
anomalies in noisy sinusoid windows. The three anomaly types are low-dimensional in the right
features: spikes dominate max |second difference| and max 3-point residual; level shifts appear in
the half-window mean difference; frequency changes leave energy at DFT bins k>=5 relative to the
k<=4 bins of the base sinusoid. 22 hand-built features (stats + 12 Goertzel magnitudes + ratios)
standardized and classified by full-batch Adam logistic regression (zero-init, no RNG) are far more
inductive-bias-matched than 64*256 raw-byte lookup weights, so dev accuracy should beat label-linear
(~0.90) at >0.95, while inference is ~22 features + 22 MACs per item — comparable or cheaper.
A class-1 bias offset is chosen on the tuning split (last 20% of train.in) to maximize accuracy under
the 10% imbalance, then the model is retrained on all of train with that offset baked into the bias.
Failure signal: dev accuracy <= label-linear, meaning the injected anomalies are not separable by
these spectral/derivative features and a learned raw-byte representation is genuinely needed.
```
```python
"""label-anofeat: anomaly-specific feature extraction + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, zero-init, single thread)
Features (per 64-sample window, x = byte*8/255 - 4): mean, std, first-half minus second-half mean,
mean|max first diff|, max|first diff|, max|second diff|, max 3-point residual (incl. endpoints),
DFT magnitudes k=1..12 (Goertzel), high-bin/low-bin magnitude ratio, max, min.
Standardized; full-batch Adam logistic regression; bias offset tuned on the last 20% of train.in,
then retrained on all train with the offset folded into the bias.
Weights format: int32 magic 0x31454641, int32 K; float32 mu[K], sd[K], w[K], b."""
import json, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

MAGIC = 0x31454641
STEPS, LR, L2 = 1500, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[1]
    d1 = np.diff(s, axis=1)
    d2 = s[:, 2:] - 2.0 * s[:, 1:-1] + s[:, :-2]
    r3 = np.abs(s[:, 1:-1] - 0.5 * (s[:, :-2] + s[:, 2:]))
    ends = np.maximum(np.abs(s[:, 1] - s[:, 0]), np.abs(s[:, -1] - s[:, -2]))
    r3max = np.maximum(r3.max(axis=1), ends)
    ks = np.arange(1, 13)
    ang = 2.0 * np.pi * np.outer(ks, np.arange(n)) / n
    mags = np.hypot(s @ np.cos(ang).T, s @ np.sin(ang).T) / n
    lo = mags[:, :4].sum(axis=1)
    hi = mags[:, 4:].sum(axis=1)
    return np.column_stack([
        s.mean(axis=1), s.std(axis=1),
        s[:, :n // 2].mean(axis=1) - s[:, n // 2:].mean(axis=1),
        np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1), np.abs(d2).max(axis=1),
        r3max, mags, hi / (lo + 1e-9), s.max(axis=1), s.min(axis=1)])


def fit(Z, y):
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    mw, vw = np.zeros(k), np.zeros(k)
    mb, vb = 0.0, 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        e = p - y
        gw = Z.T @ e / n + L2 * w
        gb = e.mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        c1, c2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
        w -= LR * (mw / c1) / (np.sqrt(vw / c2) + 1e-8)
        b -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    nfit = n - n // 5  # tuning split = last 20% of train.in, file order

    F = feats(X)
    mu0, sd0 = F[:nfit].mean(axis=0), F[:nfit].std(axis=0)
    sd0[sd0 == 0.0] = 1.0
    Z = (F - mu0) / sd0
    w, b = fit(Z[:nfit], y[:nfit])

    # choose the class-1 bias offset on the tuning split only
    sc = Z[nfit:] @ w + b
    best_d, best_a = 0.0, -1.0
    for d in np.arange(-2.0, 2.0001, 0.01):
        a = float(((sc + d > 0.0) == (y[nfit:] > 0.5)).mean())
        if a > best_a or (a == best_a and abs(d) < abs(best_d)):
            best_a, best_d = a, d

    # retrain on all of train, fold the offset into the bias
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0.0] = 1.0
    w, b = fit((F - mu) / sd, y)

    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b + best_d)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the anomaly features (see train.py) per record and applies a linear score.
 * Weights: int32 magic 0x31454641, int32 K; float32 mu[K], sd[K], w[K], b. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXLEN 4096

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

#define K 22

static void features(const unsigned char *b, int n, double *f) {
    double s[MAXLEN];
    for (int i = 0; i < n; i++) s[i] = (double)b[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += s[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; i++) { double d = s[i] - mean; var += d * d; }
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < n / 2; i++) m1 += s[i];
    for (int i = n / 2; i < n; i++) m2 += s[i];
    m1 /= (n / 2); m2 /= (n - n / 2);
    double ad1 = 0.0, md1 = 0.0;
    for (int i = 0; i + 1 < n; i++) {
        double d = fabs(s[i + 1] - s[i]);
        ad1 += d; if (d > md1) md1 = d;
    }
    ad1 /= (n > 1 ? n - 1 : 1);
    double md2 = 0.0;
    for (int i = 0; i + 2 < n; i++) {
        double d = fabs(s[i + 2] - 2.0 * s[i + 1] + s[i]);
        if (d > md2) md2 = d;
    }
    double mr3 = fabs(s[1] - s[0]);
    if (fabs(s[n - 1] - s[n - 2]) > mr3) mr3 = fabs(s[n - 1] - s[n - 2]);
    for (int i = 1; i + 1 < n; i++) {
        double d = fabs(s[i] - 0.5 * (s[i - 1] + s[i + 1]));
        if (d > mr3) mr3 = d;
    }
    double mags[12], lo = 0.0, hi = 0.0, mx = s[0], mn = s[0];
    for (int k = 1; k <= 12; k++) {
        double c = 0.0, si = 0.0;
        for (int i = 0; i < n; i++) {
            double a = 2.0 * M_PI * k * i / n;
            c += s[i] * cos(a);
            si += s[i] * sin(a);
        }
        mags[k - 1] = hypot(c, si) / n;
        if (k <= 4) lo += mags[k - 1]; else hi += mags[k - 1];
    }
    for (int i = 0; i < n; i++) {
        if (s[i] > mx) mx = s[i];
        if (s[i] < mn) mn = s[i];
    }
    f[0] = mean; f[1] = sqrt(var / n); f[2] = m1 - m2;
    f[3] = ad1; f[4] = md1; f[5] = md2; f[6] = mr3;
    for (int k = 0; k < 12; k++) f[7 + k] = mags[k];
    f[19] = hi / (lo + 1e-9);
    f[20] = mx; f[21] = mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, kf;
    memcpy(&magic, wb, 4); memcpy(&kf, wb + 4, 4);
    if (magic != 0x31454641 || kf != K ||
        nw != 8 + sizeof(float) * (3L * K + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + K, *w = sd + K;
    float bf; memcpy(&bf, w + K, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[K];
    int expect = -1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 4 || k > MAXLEN) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        if (expect < 0) expect = (int)k;
        if ((int)k != expect) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, expect); return 3; }
        features(xi, (int)k, f);
        double sc = b;
        for (int j = 0; j < K; j++) {
            double sdv = sd[j] > 0.0f ? (double)sd[j] : 1.0;
            sc += (double)w[j] * ((f[j] - (double)mu[j]) / sdv);
        }
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```