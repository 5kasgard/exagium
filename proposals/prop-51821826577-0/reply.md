```hypothesis
Family: label-anomfeat — a parametric anomaly-scorer distilled into a linear model over
interpretable per-window features (not a generic table/GBDT/kNN learner). train.py decodes the
64 bytes to signal values, extracts: mean, std, MAD, max deviation, max first difference, a
CUSUM-style drift statistic, normalized Goertzel periodogram power for k=1..16, and the
out-of-subspace residual energy after projecting onto the top-8 PCA components of the training
windows; then fits a standardised logistic regressor (Adam, deterministic seed 1). Why it should
win: all three anomaly types are near-linear in these statistics — spikes give huge maxdev/maxdiff
and residual energy, level shifts give a large CUSUM value, frequency changes move periodogram
mass to higher k — so a linear head on standardized features should beat logistic regression on
raw z-scored bytes (label-linear), at similar or lower inference cost (a few hundred flops/item,
no 64x256 tables). What would show it does not work: dev accuracy at or below the label-linear
baseline (or the majority floor ~0.895), which would mean the anomalies are not separable by
these signal statistics and a richer nonlinear family is needed.
```

```python
"""label-anomfeat: parametric anomaly features + standardized logistic head for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (decoded x = raw*8/255 - 4): mean, std, MAD (vs median), max|x-mean|,
max|diff|, CUSUM drift stat, normalized Goertzel power k=1..16, PCA residual energy (top-8 PCs).
Logistic regression on standardized features, Adam lr 3e-3, L2 1e-4, batch 64.
Weights: int32 magic 0x52455331, d, M, F; float32 fmu[F], fsd[F], pm[64], V[M][64], w[F], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC, D, M, NK = 0x52455331, 64, 8, 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xd):
    mu = Xd.mean(1)
    sd = Xd.std(1) + 1e-9
    med = np.median(Xd, axis=1)
    xc = Xd - mu[:, None]
    mad = np.abs(Xd - med[:, None]).mean(1)
    maxdev = np.abs(xc).max(1)
    maxdiff = np.abs(np.diff(Xd, axis=1)).max(1)
    cus = np.abs(np.cumsum(xc, axis=1)).max(1) / (sd * 8.0 + 1e-9)
    t = np.arange(D, dtype=np.float64)
    pk = []
    for k in range(1, NK + 1):
        ang = 2.0 * math.pi * k * t / D
        c = Xd @ np.cos(ang)
        s = Xd @ np.sin(ang)
        pk.append(c * c + s * s)
    P = np.stack(pk, 1)
    Pn = P / (P.sum(1, keepdims=True) + 1e-9)
    return np.stack([mu, sd, mad, maxdev, maxdiff, cus], 1), Pn


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Xd = X.astype(np.float64) * (8.0 / 255.0) - 4.0

    base, Pn = features(Xd)

    pm = Xd.mean(0)
    Xc = Xd - pm
    cov = Xc.T @ Xc / len(Xd)
    evals, evecs = np.linalg.eigh(cov)
    V = evecs[:, ::-1][:, :M].T.copy()  # M x 64, descending eigenvalue
    # round PCA to float32 so training matches the C inference path exactly
    pm32 = pm.astype(np.float32).astype(np.float64)
    V32 = V.astype(np.float32).astype(np.float64)
    proj = (Xc @ V32.T) @ V32
    resid = ((Xc - proj) ** 2).sum(1)

    Fall = np.concatenate([base, Pn, resid[:, None]], axis=1)
    F = Fall.shape[1]
    fmu = Fall.mean(0).astype(np.float32)
    fsd = Fall.std(0)
    fsd[fsd == 0] = 1.0
    fsd = fsd.astype(np.float32)
    Z = (Fall - fmu.astype(np.float64)) / fsd.astype(np.float64)

    rng = np.random.default_rng(SEED)
    w = np.zeros(F, np.float64)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    tstep = 0
    n = len(y)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
            g = (p - yy) / len(yy)
            gw = z.T @ g + L2 * w
            gb = g.sum()
            tstep += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** tstep)) / (np.sqrt(vw / (1 - 0.999 ** tstep)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** tstep)) / (np.sqrt(vb / (1 - 0.999 ** tstep)) + 1e-8)

    w32 = w.astype(np.float32)
    out = struct.pack("<4i", MAGIC, D, M, F)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += pm32.astype("<f4").tobytes() + V32.astype("<f4").tobytes()
    out += w32.astype("<f4").tobytes() + struct.pack("<f", float(np.float32(b)))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Features (double, same order as train.py): mean, std, MAD, maxdev, maxdiff, cusum,
 * normalized Goertzel power k=1..16, PCA residual energy. Linear score; >0 => class 1.
 * Weights: int32 magic 0x52455331, d, M, F; float32 fmu[F], fsd[F], pm[d], V[M][d], w[F], b. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || !(wb[0] == 0x31 && wb[1] == 0x53 && wb[2] == 0x45 && wb[3] == 0x52)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t M = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t F = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (d != 64 || M < 1 || M > 64 || F != 6 + 16 || M > (1 << 20) / (d > 0 ? d : 1)) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long want = 16 + 4L * (2L * F + d + (long)M * d + F + 1);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fmup = (const float *)(wb + 16);
    const float *fsdp = fmup + F;
    const float *pm = fsdp + F;
    const float *Vm = pm + d;
    const float *wv = Vm + (long)M * d;
    float bias = wv[F];
    const int K = F - 6;

    double cs[64 * 16], sn[64 * 16];
    for (int k = 1; k <= K; k++)
        for (int t = 0; t < d; t++) {
            double a = 2.0 * M_PI * k * t / d;
            cs[(k - 1) * d + t] = cos(a);
            sn[(k - 1) * d + t] = sin(a);
        }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xd = malloc(sizeof(double) * d);
    double *xc = malloc(sizeof(double) * d);
    double *srt = malloc(sizeof(double) * d);
    double *dots = malloc(sizeof(double) * M);
    double *f = malloc(sizeof(double) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mu = 0.0;
        for (int t = 0; t < d; t++) { xd[t] = xi[t] * (8.0 / 255.0) - 4.0; mu += xd[t]; }
        mu /= d;
        double var = 0.0, mad = 0.0, maxdev = 0.0, maxdiff = 0.0, cus = 0.0, cacc = 0.0;
        for (int t = 0; t < d; t++) {
            var += (xd[t] - mu) * (xd[t] - mu);
            xc[t] = xd[t] - mu;
            if (fabs(xc[t]) > maxdev) maxdev = fabs(xc[t]);
            cacc += xc[t];
            if (fabs(cacc) > cus) cus = fabs(cacc);
            if (t) { double df = fabs(xd[t] - xd[t - 1]); if (df > maxdiff) maxdiff = df; }
        }
        double sd = sqrt(var / d) + 1e-9;
        memcpy(srt, xd, sizeof(double) * d);
        qsort(srt, d, sizeof(double), cmpd);
        double med = 0.5 * (srt[d / 2 - 1] + srt[d / 2]);
        for (int t = 0; t < d; t++) mad += fabs(xd[t] - med);
        mad /= d;
        f[0] = mu; f[1] = sd; f[2] = mad; f[3] = maxdev; f[4] = maxdiff;
        f[5] = cus / (sd * 8.0 + 1e-9);
        double tot = 0.0;
        for (int q = 0; q < K; q++) {
            double c = 0.0, s = 0.0;
            for (int t = 0; t < d; t++) { c += xd[t] * cs[q * d + t]; s += xd[t] * sn[q * d + t]; }
            f[6 + q] = c * c + s * s;
            tot += f[6 + q];
        }
        tot += 1e-9;
        for (int q = 0; q < K; q++) f[6 + q] /= tot;
        for (int t = 0; t < d; t++) xc[t] = xd[t] - (double)pm[t];
        for (int m = 0; m < M; m++) {
            double dt = 0.0;
            for (int t = 0; t < d; t++) dt += xc[t] * (double)Vm[(long)m * d + t];
            dots[m] = dt;
        }
        for (int m = 0; m < M; m++)
            for (int t = 0; t < d; t++) xc[t] -= dots[m] * (double)Vm[(long)m * d + t];
        double r = 0.0;
        for (int t = 0; t < d; t++) r += xc[t] * xc[t];
        f[F - 1] = r;
        double score = (double)bias;
        for (int j = 0; j < F; j++) score += (double)wv[j] * (f[j] - (double)fmup[j]) / (double)fsdp[j];
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```