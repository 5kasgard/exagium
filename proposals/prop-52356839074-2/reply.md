```hypothesis
Family: label-wavefeat — hand-crafted signal features (level statistics, spike/jump/level-shift detectors, and a small normalized DFT magnitude profile) feeding a multinomial logistic regression trained with weighted full-batch Adam.
Why it should do well: the three injected anomaly types each map to an explicit feature — spikes to max |x − moving-mean(5)| and max |x−mean|/std, level shifts to the first-16 vs last-16 mean gap, frequency changes to DFT bin energies and the high-frequency energy ratio. A 15-dim linear model on these features is far better aligned with the generative process than 64 raw byte tables, and should beat label-linear on dev accuracy. Cost stays low (a few hundred flops per item, all features O(64)).
Failure signature: if dev accuracy of wavefeat ≤ label-linear (or the majority floor of 0.895 is not clearly exceeded), the features are mis-specified and the family should be dropped.
```

```python
"""label-wavefeat: hand-crafted signal features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-free, single thread)
Features (F=15): mean, std, max|z|, max|diff|, max|x-movingmean5|, |mean(last16)-mean(first16)|,
log1p(DFT power bins 1..8 / (64*var)), high-frequency ratio sum k=9..31 / sum k=1..31.
Weights: int32 magic 0x57464C31, F, C, D(=input bytes); float32 mu[F], sd[F], W[C][F], b[C]."""
import json, math, struct, sys

import numpy as np

LR, L2, ITERS = 0.05, 1e-4, 3000
MAGIC = 0x57464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = np.asarray(X, dtype=np.float64)
    x = X * (8.0 / 255.0) - 4.0
    n, d = x.shape
    mean = x.mean(axis=1)
    var = x.var(axis=1)
    sd = np.sqrt(var)
    safe_sd = np.where(sd > 1e-12, sd, 1.0)
    maxz = np.where(sd > 1e-12, np.abs(x - mean[:, None]).max(axis=1) / safe_sd, 0.0)
    maxdiff = np.abs(np.diff(x, axis=1)).max(axis=1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    idx = np.arange(d)
    lo = np.maximum(idx - 2, 0)
    hi = np.minimum(idx + 2, d - 1)
    mm = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)
    movresid = np.abs(x - mm).max(axis=1)
    shift = np.abs(x[:, d // 2:].mean(axis=1) - x[:, : d // 2].mean(axis=1))
    F = np.fft.rfft(x, axis=1)
    P = (F.real ** 2 + F.imag ** 2)[:, 1:]
    denom = np.where(var > 1e-12, var * d, 1.0)
    spec = np.where((var > 1e-12)[:, None], P[:, :8] / denom[:, None], 0.0)
    spec = np.log1p(spec)
    tot = P.sum(axis=1)
    hf = np.where(tot > 1e-18, P[:, 8:].sum(axis=1) / np.where(tot > 1e-18, tot, 1.0), 0.0)
    return np.column_stack([mean, sd, maxz, maxdiff, movresid, shift, spec, hf])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = features(X)
    mu = Fv.mean(axis=0)
    sd = Fv.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = ((Fv - mu) / sd).astype(np.float64)
    n, k = Z.shape
    W = np.zeros((C, k))
    b = np.zeros(C)
    cw = np.empty(n)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = n / (C * np.maximum(cnt[y], 1.0))
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, ITERS + 1):
        S = Z @ W.T + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        Pw = P * cw[:, None]
        Pw[np.arange(n), y] -= cw
        gW = (Pw.T @ Z) / n + L2 * W
        gb = Pw.sum(axis=0) / n
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW * gW
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb
        W -= LR * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= LR * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    out = struct.pack("<4i", MAGIC, k, C, X.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-wavefeat: ./infer weights.bin in.rec N
 * Features computed identically to train.py (double precision), then linear argmax.
 * Weights: int32 magic 0x57464C31, F, C, D; float32 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define MAXF 64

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

static double x[MAXD];

static void feats(const unsigned char *b, int d, double *f) {
    double mean = 0, var = 0;
    for (int i = 0; i < d; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= d;
    double sd = sqrt(var);
    f[0] = mean; f[1] = sd;
    double maxz = 0, maxres = 0, maxdiff = 0;
    for (int i = 0; i < d; i++) {
        if (sd > 1e-12) { double z = fabs(x[i] - mean) / sd; if (z > maxz) maxz = z; }
        if (i + 1 < d) { double dv = fabs(x[i + 1] - x[i]); if (dv > maxdiff) maxdiff = dv; }
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > d - 1 ? d - 1 : i + 2;
        double s = 0;
        for (int j = lo; j <= hi; j++) s += x[j];
        double r = fabs(x[i] - s / (hi - lo + 1));
        if (r > maxres) maxres = r;
    }
    f[2] = sd > 1e-12 ? maxz : 0.0;
    f[3] = maxdiff;
    f[4] = maxres;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < d / 2; i++) m1 += x[i];
    for (int i = d / 2; i < d; i++) m2 += x[i];
    f[5] = fabs(m2 / (d - d / 2) - m1 / (d / 2));
    double P[64], tot = 0, spec = 0;
    for (int kk = 1; kk <= d / 2 - 1 && kk < 64; kk++) {
        double cr = 0, ci = 0;
        for (int i = 0; i < d; i++) {
            double a = 2.0 * M_PI * kk * i / d;
            cr += x[i] * cos(a); ci += x[i] * sin(a);
        }
        P[kk] = cr * cr + ci * ci;
        tot += P[kk];
    }
    for (int kk = 1; kk <= 8 && kk <= d / 2 - 1; kk++) {
        double p = (sd > 1e-12 && var > 1e-12) ? P[kk] / (var * d) : 0.0;
        f[5 + kk] = log1p(p);
    }
    double hf = tot > 1e-18 ? 0.0 : 0.0;
    if (tot > 1e-18) {
        double ph = 0;
        for (int kk = 9; kk <= d / 2 - 1; kk++) ph += P[kk];
        hf = ph / tot;
    }
    f[14] = hf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x57464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || d < 1 || d > MAXD ||
        nw != 16 + 4L * (2L * F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *b = W + (long)C * F;
    unsigned char *inp = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], z[MAXF], sc[256];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(inp, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            const float *w = W + (long)c * F;
            for (int j = 0; j < F; j++) s += w[j] * z[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```