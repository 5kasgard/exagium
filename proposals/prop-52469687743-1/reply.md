hypothesis
label-tsfa: regularized logistic regression on 8 temporal features (mean, half-mean difference, max/mean absolute first difference, range, second-difference energy, zero-crossing rate, lag-1 autocorrelation). Spikes, level shifts and frequency changes each move several features far from the sinusoid norm, so a linear separator on standardized features should be accurate and extremely cheap at inference. Failure: dev accuracy not above label-linear or cost per item not clearly lower.

python
```python
import json, struct, sys
import numpy as np

MAGIC = 0x54534641  # 'TSFA'
N_FEAT = 8
L2 = 1e-6
MAX_ITER = 500
TOL = 1e-10


def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        if i + 4 > len(data):
            break
        k = struct.unpack_from("<I", data, i)[0]
        if i + 4 + k > len(data):
            break
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n, 64) uint8 -> (n, 8) float64
    x = X.astype(np.float64)
    F = np.empty((x.shape[0], N_FEAT), dtype=np.float64)
    F[:, 0] = x.mean(axis=1)
    F[:, 1] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    d = x[:, 1:] - x[:, :-1]
    F[:, 2] = np.abs(d).max(axis=1)
    F[:, 3] = np.abs(d).mean(axis=1)
    F[:, 4] = x.max(axis=1) - x.min(axis=1)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    F[:, 5] = np.sum(d2 * d2, axis=1)
    m = x.mean(axis=1, keepdims=True)
    a = x - m
    prod = a[:, 1:] * a[:, :-1]
    F[:, 6] = np.count_nonzero(prod < 0.0, axis=1) / 63.0
    num = np.sum(a[:, 1:] * a[:, :-1], axis=1)
    den = np.sum(a * a, axis=1)
    F[:, 7] = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    C = int(card["classes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]

    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Fz = (F - mu) / sd

    # IRLS for L2-regularized logistic regression (bias unpenalized)
    Xa = np.concatenate([Fz, np.ones((n, 1), dtype=np.float64)], axis=1)
    nf = Fz.shape[1]
    theta = np.zeros(nf + 1, dtype=np.float64)
    for _ in range(MAX_ITER):
        eta = Xa @ theta
        p = np.empty_like(eta)
        pos = eta >= 0
        p[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
        ex = np.exp(eta[~pos])
        p[~pos] = ex / (1.0 + ex)
        r = p - y
        v = p * (1.0 - p)
        grad = (Xa.T @ r) / n
        grad[:nf] += L2 * theta[:nf]
        H = (Xa.T * v) @ Xa / n
        H[:nf, :nf] += L2 * np.eye(nf)
        try:
            delta = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(H, grad, rcond=None)[0]
        theta -= delta
        if np.max(np.abs(delta)) < TOL:
            break

    w = theta[:nf].astype(np.float32)
    b = np.float32(theta[nf])
    out = struct.pack("<4i", MAGIC, d, nf, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.tobytes()
    out += b.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

c
```c
/* label-tsfa: temporal-feature logistic regression for anomaly detection.
 * ./infer weights.bin in.rec N  (C11, libc only)
 * Weights: magic, d=64, nf=8, C=2, then float32 mu[8], sd[8], w[8], bias. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (*n && fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)((k >> 8) & 255),
                          (unsigned char)((k >> 16) & 255), (unsigned char)((k >> 24) & 255)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)wbuf[0] | ((int32_t)wbuf[1] << 8) | ((int32_t)wbuf[2] << 16) | ((int32_t)wbuf[3] << 24);
    int d = (int32_t)wbuf[4] | ((int32_t)wbuf[5] << 8) | ((int32_t)wbuf[6] << 16) | ((int32_t)wbuf[7] << 24);
    int nf = (int32_t)wbuf[8] | ((int32_t)wbuf[9] << 8) | ((int32_t)wbuf[10] << 16) | ((int32_t)wbuf[11] << 24);
    int C = (int32_t)wbuf[12] | ((int32_t)wbuf[13] << 8) | ((int32_t)wbuf[14] << 16) | ((int32_t)wbuf[15] << 24);
    if (magic != 0x54534641 || d != 64 || nf != 8 || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16 + 4L * (3L * (long)nf + 1L);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f32 = (const float *)(wbuf + 16);
    double mu[8], sd[8], w[8], bias;
    for (int i = 0; i < 8; i++) mu[i] = (double)f32[i];
    for (int i = 0; i < 8; i++) sd[i] = (double)f32[8 + i];
    for (int i = 0; i < 8; i++) w[i] = (double)f32[16 + i];
    bias = (double)f32[24];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double v[64];
        for (int j = 0; j < 64; j++) v[j] = (double)xi[j];

        double f[8];
        double sum = 0.0;
        for (int j = 0; j < 64; j++) sum += v[j];
        double mean = sum / 64.0;
        f[0] = mean;

        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < 32; j++) s1 += v[j];
        for (int j = 32; j < 64; j++) s2 += v[j];
        f[1] = s1 / 32.0 - s2 / 32.0;

        double maxad = 0.0, meanad = 0.0, vmax = v[0], vmin = v[0];
        for (int j = 1; j < 64; j++) {
            double diff = v[j] - v[j - 1];
            double ad = diff < 0.0 ? -diff : diff;
            if (ad > maxad) maxad = ad;
            meanad += ad;
            if (v[j] > vmax) vmax = v[j];
            if (v[j] < vmin) vmin = v[j];
        }
        f[2] = maxad;
        f[3] = meanad / 63.0;
        f[4] = vmax - vmin;

        double se = 0.0;
        for (int j = 1; j < 63; j++) {
            double dd = v[j + 1] - 2.0 * v[j] + v[j - 1];
            se += dd * dd;
        }
        f[5] = se;

        double a[64];
        for (int j = 0; j < 64; j++) a[j] = v[j] - mean;
        long zc = 0;
        for (int j = 1; j < 64; j++) if (a[j] * a[j - 1] < 0.0) zc++;
        f[6] = (double)zc / 63.0;

        double num = 0.0, den = 0.0;
        for (int j = 0; j < 64; j++) den += a[j] * a[j];
        for (int j = 1; j < 64; j++) num += a[j] * a[j - 1];
        f[7] = den > 1e-9 ? num / den : 0.0;

        double logit = bias;
        for (int j = 0; j < 8; j++) {
            double fz = (f[j] - mu[j]) / sd[j];
            logit += w[j] * fz;
        }
        unsigned char pred = (unsigned char)(logit > 0.0 ? 1 : 0);
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```