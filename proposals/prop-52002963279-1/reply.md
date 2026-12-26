```hypothesis
Family: residual-feature MLP ("resid-mlp"): decode each 64-byte window to floats, subtract a rolling-median-of-5 baseline, and compute 8 interpretable anomaly features (max robust residual, MAD scale, residual std, half-mean difference = level shift, zero crossings of residual, mean |diff|, max|diff|/std(diff), diff-energy/variance ratio = frequency change, mean top-3 residuals). A small 16-unit ReLU MLP on the standardized features is trained with Adam and exported as raw weights; infer.c recomputes the same features in double.
Why: the three injected anomaly types (spike, level shift, frequency change) each map to one or two of these features almost linearly separably, so a tiny net on them should beat raw-byte linear tables (label-linear ≈ 0.9595) and approach feat-mlp at a few hundred instructions per item instead of ~500k, since inference is O(64) with no per-byte tables.
Failure mode: if the sinusoid phase varies per window so the median baseline leaves large normal residuals, or feature distributions of anomalous and normal windows overlap heavily, dev accuracy will stay at or below label-linear, which refutes the hypothesis.
```

```python
"""Residual-feature MLP for the anomaly task (family: resid-mlp).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Decode bytes to floats, subtract rolling-median-of-5 baseline, compute 8 anomaly features, standardize,
train a 16-unit ReLU MLP with Adam, export: int32 magic 0x52464131, NF, H, C; float32 mean[NF], sd[NF],
W1[NF*H], b1[H], W2[H*C], b2[C]. infer.c recomputes identical features in double."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

MAGIC = 0x52464131
NF, H, C = 8, 16, 2
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    X = B.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    idx = np.clip(np.arange(64)[None, :, None] + np.arange(-2, 3)[None, None, :], 0, 63)
    med = np.median(X[:, idx], axis=2)
    r = X - med
    ar = np.abs(r)
    mad = np.median(ar, axis=1)
    scale = 1.4826 * mad + 1e-6
    f1 = ar.max(axis=1) / scale
    f8 = np.sort(ar, axis=1)[:, -3:].mean(axis=1) / scale
    f2 = r.std(axis=1)
    f3 = X[:, 32:].mean(axis=1) - X[:, :32].mean(axis=1)
    s = np.sign(r)
    f4 = (s[:, 1:] != s[:, :-1]).sum(axis=1).astype(np.float64)
    dx = np.diff(X, axis=1)
    f5 = np.abs(dx).mean(axis=1)
    f6 = np.abs(dx).max(axis=1) / (dx.std(axis=1) + 1e-6)
    f7 = (dx * dx).mean(axis=1) / (X.var(axis=1) + 1e-6)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1), n


def main():
    json.load(open(sys.argv[1]))
    B = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F, n = features(B)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.clip((F - mu) / sd, -8.0, 8.0).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hmask = S > 0
            h = S * hmask
            g = h @ W2 + b2
            g = g - g.max(axis=1, keepdims=True)
            P = np.exp(g)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g /= len(yy)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* resid-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 8 residual features in double (matching train.py), then a 16-unit ReLU MLP.
 * Weights: int32 magic 0x52464131, NF, H, C; float32 mean[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8
#define H 16
#define CLS 2
#define D 64
#define MAGIC 0x52464131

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

/* median of m doubles in buf (m even: average the two middle values, like numpy) */
static double median_of(double *buf, int m) {
    qsort(buf, m, sizeof(double), cmpd);
    return m & 1 ? buf[m / 2] : 0.5 * (buf[m / 2 - 1] + buf[m / 2]);
}

static int sgn(double v) { return (v > 0) - (v < 0); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], h = hd[2], c = hd[3];
    long want = 16L + 4L * (2L * nf + (long)nf * h + h + (long)h * c + c);
    if (nf != NF || h != H || c != CLS || nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4), *sd = mean + NF, *W1 = sd + NF;
    const float *b1 = W1 + (long)NF * H, *W2 = b1 + H, *b2 = W2 + (long)H * CLS;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xb[D], win[5], rbuf[D], sbuf[D], dxbuf[D - 1], hid[H];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int t = 0; t < D; t++) xb[t] = xi[t] * (8.0 / 255.0) - 4.0;
        for (int t = 0; t < D; t++) {
            for (int o = 0; o < 5; o++) {
                int u = t + o - 2;
                if (u < 0) u = 0;
                if (u > D - 1) u = D - 1;
                win[o] = xb[u];
            }
            rbuf[t] = xb[t] - median_of(win, 5);
            sbuf[t] = rbuf[t] < 0 ? -rbuf[t] : rbuf[t];
        }
        double mad = median_of(sbuf, D);
        double scale = 1.4826 * mad + 1e-6;
        double mx = sbuf[0], sum = 0.0;
        for (int t = 0; t < D; t++) { if (sbuf[t] > mx) mx = sbuf[t]; sum += sbuf[t]; }
        double f1 = mx / scale;
        double f8 = (sum - sbuf[0] - sbuf[1]) / 3.0 / scale; /* replaced below by exact top-3 */
        { /* exact top-3: sort a copy of sbuf ascending, take last three */
            double tmp[D];
            memcpy(tmp, sbuf, sizeof(double) * D);
            qsort(tmp, D, sizeof(double), cmpd);
            f8 = (tmp[D - 1] + tmp[D - 2] + tmp[D - 3]) / 3.0 / scale;
        }
        double rsum = 0.0, rsum2 = 0.0;
        for (int t = 0; t < D; t++) { rsum += rbuf[t]; rsum2 += rbuf[t] * rbuf[t]; }
        double rmean = rsum / D;
        double f2 = 0.0;
        for (int t = 0; t < D; t++) { double d = rbuf[t] - rmean; f2 += d * d; }
        f2 = sqrt(f2 / D);
        double lmean = 0.0, rmean2 = 0.0;
        for (int t = 0; t < 32; t++) { lmean += xb[t]; rmean2 += xb[t + 32]; }
        double f3 = rmean2 / 32.0 - lmean / 32.0;
        int zc = 0;
        for (int t = 1; t < D; t++) if (sgn(rbuf[t]) != sgn(rbuf[t - 1])) zc++;
        double f4 = (double)zc;
        double dsum = 0.0, dsum2 = 0.0, dmax = 0.0, xmean = 0.0, xmean2 = 0.0;
        for (int t = 0; t < D - 1; t++) {
            double d = xb[t + 1] - xb[t];
            dxbuf[t] = d;
            double ad = d < 0 ? -d : d;
            dsum += ad;
            dsum2 += d * d;
            if (ad > dmax) dmax = ad;
        }
        double f5 = dsum / (D - 1);
        double dmean = dsum / (D - 1);
        double dv = 0.0;
        for (int t = 0; t < D - 1; t++) { double d = dxbuf[t] - dmean; dv += d * d; }
        double f6 = dmax / (sqrt(dv / (D - 1)) + 1e-6);
        for (int t = 0; t < D; t++) { xmean += xb[t]; xmean2 += xb[t] * xb[t]; }
        xmean /= D;
        double xv = xmean2 / D - xmean * xmean;
        double f7 = dsum2 / (D - 1) / (xv + 1e-6);
        double f[NF] = {f1, f2, f3, f4, f5, f6, f7, f8};
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)mean[j]) / ((double)sd[j]);
            if (z > 8.0) z = 8.0;
            if (z < -8.0) z = -8.0;
            for (int u = 0; u < H; u++) hid[u] = (j ? hid[u] : 0.0) + z * (double)W1[j * H + u] + (j ? 0.0 : (double)b1[u]);
        }
        double sc[CLS];
        for (int cc = 0; cc < CLS; cc++) {
            sc[cc] = (double)b2[cc];
            for (int u = 0; u < H; u++) {
                double hv = hid[u] > 0.0 ? hid[u] : 0.0;
                sc[cc] += hv * (double)W2[u * CLS + cc];
            }
        }
        unsigned char best = 0;
        for (int cc = 1; cc < CLS; cc++) if (sc[cc] > sc[best]) best = (unsigned char)cc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```