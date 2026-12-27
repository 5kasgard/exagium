```hypothesis
Family: "label-resid" — a residual-statistics discriminant. The card says windows are noisy sinusoids with
one of three injected effects (point spike, level shift, frequency change). Instead of a generic table/linear
model over bytes, train per-position mean/sd, per-position first-difference mean/sd and mean-square, then map
each window to 5 physical features: max |z|, mean |z|, max normalized jump, first-half vs second-half mean
shift, and log mean normalized residual energy (captures frequency change). A balanced logistic regression on
these 5 standardized features is stored in the weights. Inference is O(d) adds with no lookup tables, so it
should be far cheaper per item than label-linear and much more accurate, since the three anomaly types each
map to an explicit feature. Falsification: if dev accuracy is <= label-linear or below ~0.90, the residuals
are not Gaussian-ish enough for these features and the family fails.
```

```python
"""label-resid: residual-statistics logistic discriminant for fixed-size ordinal byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Learns per-position mean/sd, first-difference mean/sd/mean-square on train, then 5 features per window
(max|z|, mean|z|, max normalized jump, half-vs-half mean shift, log mean normalized residual energy) and a
class-balanced L2 logistic regression on their standardized values.
Weights: int32 magic 0x4C415231, d, nf(=5), 0; float32 mu[d], sd[d], jm[d-1], js[d-1], jq[d-1],
fmu[nf], fsd[nf], W[nf], b[1]."""
import json, struct, sys

import numpy as np

SEED = 1
STEPS, LR, L2 = 4000, 0.3, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B, mu, sd, jm, js, jq, half):
    Z = (B - mu) / sd
    D = np.diff(Z, axis=1)
    f1 = np.abs(Z).max(1)
    f2 = np.abs(Z).mean(1)
    f3 = np.abs((D - jm) / js).max(1)
    f4 = np.abs(Z[:, half:].mean(1) - Z[:, :half].mean(1)) * np.sqrt(half)
    f5 = np.log(((D - jm) ** 2 / jq).mean(1) + 1e-12)
    return np.stack([f1, f2, f3, f4, f5], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    half = d // 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    B = X.astype(np.float64)

    mu = B.mean(0)
    sd = B.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (B - mu) / sd
    D = np.diff(Z, axis=1)
    jm = D.mean(0)
    js = D.std(0)
    js = np.where(js < 1e-9, 1e-9, js)
    jq = ((D - jm) ** 2).mean(0)
    jq = np.where(jq < 1e-12, 1e-12, jq)

    F = features(B, mu, sd, jm, js, jq, half)
    fmu = F.mean(0)
    fsd = F.std(0)
    fsd = np.where(fsd < 1e-9, 1.0, fsd)
    Fs = (F - fmu) / fsd

    n = len(y)
    npos = max(int(y.sum()), 1)
    sw = np.where(y == 1, (n - npos) / npos, 1.0)
    W = np.zeros(Fs.shape[1])
    b = 0.0
    for _ in range(STEPS):
        p = 1.0 / (1.0 + np.exp(-(Fs @ W + b)))
        g = (p - y) * sw
        gw = (Fs * g[:, None]).sum(0) / n + L2 * W
        gb = g.sum() / n
        W -= LR * gw
        b -= LR * gb

    out = struct.pack("<4i", 0x4C415231, d, Fs.shape[1], 0)
    for arr in (mu, sd, jm, js, jq, fmu, fsd, W):
        out += arr.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid infer: ./infer weights.bin in.rec N
 * Recomputes the 5 residual features per window and applies the stored logistic model.
 * Weights: int32 magic 0x4C415231, d, nf, 0; float32 mu[d] sd[d] jm[d-1] js[d-1] jq[d-1] fmu[nf] fsd[nf] W[nf] b. */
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

static float getf(const unsigned char *p) { float v; memcpy(&v, p, 4); return v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, nf, zero;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4); memcpy(&zero, wb + 12, 4);
    if (magic != 0x4C415231 || d < 2 || d > 4096 || nf != 5 || zero != 0 ||
        nw != 16L + 4L * (2L * d + 3L * (d - 1) + 2L * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *p = wb + 16;
    const unsigned char *mu = p; p += 4L * d;
    const unsigned char *sd = p; p += 4L * d;
    const unsigned char *jm = p; p += 4L * (d - 1);
    const unsigned char *js = p; p += 4L * (d - 1);
    const unsigned char *jq = p; p += 4L * (d - 1);
    const unsigned char *fmu = p; p += 4L * nf;
    const unsigned char *fsd = p; p += 4L * nf;
    const unsigned char *W = p; p += 4L * nf;
    double bias = getf(p);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    double *z = malloc(sizeof(double) * d);
    int half = d / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double zmax = 0.0, zmab = 0.0, dmax = 0.0, e = 0.0, m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < d; j++) {
            z[j] = ((double)xi[j] - getf(mu + 4L * j)) / getf(sd + 4L * j);
            double a = fabs(z[j]);
            if (a > zmax) zmax = a;
            zmab += a;
            if (j < half) m1 += z[j]; else m2 += z[j];
            if (j > 0) {
                double dd = z[j] - z[j - 1];
                double dj = (dd - getf(jm + 4L * (j - 1))) / getf(js + 4L * (j - 1));
                if (fabs(dj) > dmax) dmax = fabs(dj);
                e += (dd - getf(jm + 4L * (j - 1))) * (dd - getf(jm + 4L * (j - 1))) / getf(jq + 4L * (j - 1));
            }
        }
        zmab /= d;
        e /= (d - 1);
        double shift = fabs(m2 - m1) * sqrt((double)half);
        double rlog = log(e + 1e-12);
        double f[5] = {zmax, zmab, dmax, shift, rlog};
        double s = bias;
        for (int j = 0; j < nf; j++)
            s += ((f[j] - getf(fmu + 4L * j)) / getf(fsd + 4L * j)) * getf(W + 4L * j);
        out1 = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```