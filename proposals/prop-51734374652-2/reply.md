```hypothesis
Family: label-specmlp — a small MLP over hand-built spectral/residual features of the 64-sample
window, with the trigonometric basis stored in the weights file so inference needs no libm trig.

Why it should win: the three anomaly types have crisp scalar signatures a per-position byte-linear
model (label-linear) can only approximate with many features ANDed implicitly: a spike shows up as
max |x_t - mean| and max |first difference|; a level shift as (mean of second half - mean of first
half); a frequency change as spectral-flatness (peak harmonic power / total variance) plus depressed
log-power at the dominant harmonic. Harmonic powers at 8 known frequencies plus these 6 scalars
(14 features) give a translation-tolerant representation; a 16-unit ReLU head on top can form the
conjunctions ("low peak ratio AND high maxdev" etc.) that a purely linear model cannot.

Inference cost is tiny: one pass over the window (O(d) + O(d*K) fused multiply-adds against a
float32 basis table), one 14x16 and one 16x2 matmul — expected well under label-linear's cost,
which does 64 table lookups accumulating 2 floats each plus softmax-free argmax over raw bytes.

Falsification: if dev accuracy of this family does not exceed label-linear (or match it at clearly
lower ns/item), the scalar features are missing the discriminative structure and the family fails.
```

```python
"""Spectral-residual feature MLP for fixed-size byte windows (anomaly task).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)

Each window is decoded to doubles v = byte*(8/255) - 4.  Features (F = K+6, K=8):
  log1p(power_k) for harmonics k=1..K (power = amplitude^2 of cos/sin at 2*pi*k*t/d, on the
  mean-centered window), mean, variance, max |first difference|, second-half mean minus first-half
  mean, max |x - mean|, and peak_ratio = max power / (variance + 1e-6).
A 16-unit ReLU hidden layer + softmax head is trained with Adam (lr 3e-3, L2 1e-4, batch 64,
epochs min(100, ceil(600000/n))).  The float32 cos/sin basis table is exported so infer.c needs
no trigonometry.

weights.bin format (all little-endian):
  int32 magic 0x314D4E41, d, K, F, H, C            (24 bytes header)
  float32 basis[2*K][d]                             (row 2k = cos, row 2k+1 = sin for harmonic k+1)
  float32 mu[F], sd[F]                              (train-split feature standardization)
  float32 W1[F][H], b1[H], W2[H][C], b2[C]          (H > 0 always)
"""
import json, math, struct, sys

import numpy as np

MAGIC = 0x314D4E41
K = 8
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_basis(d):
    t = np.arange(d, dtype=np.float64)
    B = np.empty((2 * K, d), dtype=np.float32)
    for k in range(1, K + 1):
        B[2 * (k - 1)] = np.cos(2.0 * math.pi * k * t / d)
        B[2 * (k - 1) + 1] = np.sin(2.0 * math.pi * k * t / d)
    return B


def features(X, basis):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    mean = v.mean(axis=1)
    c = v - mean[:, None]
    var = (c * c).mean(axis=1)
    maxdiff = np.abs(np.diff(v, axis=1)).max(axis=1)
    h = d // 2
    half = v[:, h:].mean(axis=1) - v[:, :h].mean(axis=1)
    maxdev = np.abs(c).max(axis=1)
    powf = np.empty((n, K), dtype=np.float64)
    best = np.zeros(n, dtype=np.float64)
    bf = basis.astype(np.float64)
    for k in range(K):
        ck = (c * bf[2 * k][None, :]).sum(axis=1) * (2.0 / d)
        sk = (c * bf[2 * k + 1][None, :]).sum(axis=1) * (2.0 / d)
        p = ck * ck + sk * sk
        powf[:, k] = np.log1p(p)
        np.maximum(best, p, out=best)
    ratio = best / (var + 1e-6)
    cols = [powf[:, k] for k in range(K)] + [mean, var, maxdiff, half, maxdev, ratio]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = K + 6
    rng = np.random.default_rng(SEED)

    basis = make_basis(d)
    Fr = features(X, basis)
    mu = Fr.mean(axis=0)
    sd = Fr.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((Fr - mu) / sd).astype(np.float32)

    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            a = z @ W1 + b1
            hh = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(hh @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hh.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<6i", MAGIC, d, K, F, H, C)
    out += basis.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Spectral-residual feature MLP for anomaly windows: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: see train.py.  All feature math in double, basis from the stored float32 table
 * (no libm trig at inference). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x314D4E41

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], H = hd[4], C = hd[5];
    if (d < 4 || K < 1 || F != 2 * K + 6 || H < 1 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long want = 24 + 4L * (2L * K * d + 2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *basis = (const float *)(hd + 6);
    const float *mu = basis + 2L * K * d, *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *cen = malloc(sizeof(double) * d);
    float *hid = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);
    if (!v || !cen || !hid || !sc) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { v[j] = (double)xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= d;
        double var = 0.0, maxdev = 0.0, maxdiff = 0.0, bestp = 0.0;
        for (int j = 0; j < d; j++) {
            cen[j] = v[j] - mean;
            var += cen[j] * cen[j];
            double a = cen[j] < 0 ? -cen[j] : cen[j];
            if (a > maxdev) maxdev = a;
            if (j > 0) {
                double df = v[j] - v[j - 1];
                if (df < 0) df = -df;
                if (df > maxdiff) maxdiff = df;
            }
        }
        var /= d;
        double half = 0.0;
        int h2 = d / 2;
        for (int j = h2; j < d; j++) half += v[j];
        for (int j = 0; j < h2; j++) half -= v[j];
        half /= d;
        for (int kk = 0; kk < K; kk++) {
            const float *bc = basis + 2L * kk * d, *bs = bc + d;
            double ck = 0.0, sk = 0.0;
            for (int j = 0; j < d; j++) { ck += cen[j] * (double)bc[j]; sk += cen[j] * (double)bs[j]; }
            ck *= 2.0 / d; sk *= 2.0 / d;
            double p = ck * ck + sk * sk;
            if (p > bestp) bestp = p;
        }
        double feat[64];
        if (F > 64) { fprintf(stderr, "bad F\n"); return 3; }
        int f = 0;
        for (int kk = 0; kk < K; kk++) {
            /* recompute log1p per k: need each power; recompute is wasteful, so redo loop storing powers */
            (void)kk; (void)f;
            break;
        }
        double pw[32];
        if (K > 32) { fprintf(stderr, "bad K\n"); return 3; }
        for (int kk = 0; kk < K; kk++) {
            const float *bc = basis + 2L * kk * d, *bs = bc + d;
            double ck = 0.0, sk = 0.0;
            for (int j = 0; j < d; j++) { ck += cen[j] * (double)bc[j]; sk += cen[j] * (double)bs[j]; }
            ck *= 2.0 / d; sk *= 2.0 / d;
            pw[kk] = ck * ck + sk * sk;
        }
        for (int kk = 0; kk < K; kk++) {
            double p = pw[kk] > 0.0 ? log1p(pw[kk]) : 0.0;
            feat[f++] = p;
        }
        feat[f++] = mean;
        feat[f++] = var;
        feat[f++] = maxdiff;
        feat[f++] = half;
        feat[f++] = maxdev;
        feat[f++] = bestp / (var + 1e-6);
        if (f != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < F; j++) a += (feat[j] - (double)mu[j]) / (double)sd[j] * (double)W1[(long)j * H + u];
            hid[u] = a > 0.0f ? (float)a : 0.0f;
        }
        double s0 = (double)b2[0], s1 = (double)b2[1];
        for (int u = 0; u < H; u++) {
            s0 += (double)hid[u] * (double)W2[(long)u * C];
            s1 += (double)hid[u] * (double)W2[(long)u * C + 1];
        }
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```