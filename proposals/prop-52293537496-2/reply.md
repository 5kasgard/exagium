```hypothesis
Family: label-linspec — a hand-crafted "anomaly signature" feature set (level shift, per-half 32-point Goertzel spectra, linear-trend residual spike stats, max step) feeding a tiny 2-layer MLP trained in train.py. The three injected anomaly types (spike, level shift, frequency change) map almost one-to-one onto max-residual, half-mean difference, and half-spectrum change, so ~10 interpretable features should separate classes far better than 64 raw bytes through a generic linear table, at a few thousand instructions per item (no per-byte table walk, only two 6-harmonic half-DFTs and a linear fit). Failure signature: if dev accuracy stays near the 0.905 majority floor or below label-linear, the features are being swamped by noise/scale-2 quantization and the family is dead.
```
```python
"""label-linspec: anomaly-signature features + small MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, numpy only)
Features (10, all from the 64 dequantized samples x = b/255*8-4):
  f_level  mean(x[32:])-mean(x[:32])            (level shift)
  f_spec   log energy ratio of half spectra     (frequency change / energy)
  f_dom    |argmax freq half1 - argmax freq half2|
  f_mag    sum |M2[k]-M1[k]| / (e1+e2)          (spectrum shape change)
  f_domr   log ratio of dominant magnitudes
  f_spike  max |residual| after global linear fit
  f_std    std of that residual
  f_smean  mean |residual|
  f_pos    argmax |residual| position / 63
  f_maxd   max |first difference|
Weights: int32 magic 0x46454131, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, F, LR, L2, BATCH, EPOCHS, POSW, EPS = 1, 16, 10, 1e-2, 1e-4, 64, 400, 3.0, 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = len(x)
    h1, h2 = x[:, :32], x[:, 32:]
    f_level = h2.mean(1) - h1.mean(1)
    t32 = np.arange(32, dtype=np.float64)

    def mags(v):
        M = np.empty((len(v), 6))
        for k in range(1, 7):
            ang = 2.0 * math.pi * k * t32 / 32.0
            M[:, k - 1] = np.hypot(v @ np.cos(ang), v @ np.sin(ang)) / 16.0
        return M

    M1, M2 = mags(h1), mags(h2)
    e1 = np.sqrt((M1 ** 2).sum(1)); e2 = np.sqrt((M2 ** 2).sum(1))
    k1 = M1.argmax(1); k2 = M2.argmax(1)
    f_spec = np.log(e2 + EPS) - np.log(e1 + EPS)
    f_dom = np.abs(k1 - k2).astype(np.float64)
    f_mag = np.abs(M2 - M1).sum(1) / (e1 + e2 + EPS)
    f_domr = np.log(M2[np.arange(n), k1] + EPS) - np.log(M1[np.arange(n), k1] + EPS)
    t = np.arange(64, dtype=np.float64)
    tm = t - 31.5
    tv = (tm * tm).sum()
    slope = (x * tm).sum(1) / tv
    a = x.mean(1) - slope * 31.5
    r = x - (a[:, None] + slope[:, None] * t)
    ar = np.abs(r)
    f_spike = ar.max(1); f_std = r.std(1); f_smean = ar.mean(1); f_pos = ar.argmax(1) / 63.0
    f_maxd = np.abs(np.diff(x, axis=1)).max(1)
    return np.stack([f_level, f_spec, f_dom, f_mag, f_domr, f_spike, f_std, f_smean, f_pos, f_maxd], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Fv = feats(X)
    mu = Fv.mean(0); sd = Fv.std(0); sd[sd == 0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float64)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.normal(0.0, math.sqrt(2.0 / F), (F, H))).astype(np.float64)
    b1 = np.zeros(H); W2 = (rng.normal(0.0, math.sqrt(2.0 / H), (H, C))).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    sw = np.where(y == 1, POSW, 1.0) / np.where(y == 1, POSW, 1.0).sum() * n
    tstep = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, w = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1; h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            G = P.copy(); G[np.arange(len(yy)), yy] -= 1.0
            G *= (w / w.sum())[:, None]
            gh = (G @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ G + L2 * W2, G.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)
    out = struct.pack("<4i", 0x46454131, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-linspec infer: ./infer weights.bin in.rec N
 * Recomputes the 10 anomaly-signature features in double, then a ReLU MLP.
 * Weights: int32 magic 0x46454131, F, H, C; float32 mu[F] sd[F] W1[F*H] b1[H] W2[H*C] b2[C]. */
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

static void half_mags(const double *v, double *M) {
    for (int k = 1; k <= 6; k++) {
        double re = 0.0, im = 0.0, w = 2.0 * M_PI * k / 32.0;
        for (int t = 0; t < 32; t++) {
            re += v[t] * cos(w * t);
            im += v[t] * sin(w * t);
        }
        M[k - 1] = sqrt(re * re + im * im) / 16.0;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 4096 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W1 = sd + F,
                *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *h = malloc(sizeof(double) * H), *s = malloc(sizeof(double) * C);
    double feat[10], M1[6], M2[6], xx[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double m1 = 0.0, m2 = 0.0;
        for (int t = 0; t < 32; t++) {
            xx[t] = xi[t] / 255.0 * 8.0 - 4.0; m1 += xx[t];
            xx[t + 32] = xi[t + 32] / 255.0 * 8.0 - 4.0; m2 += xx[t + 32];
        }
        m1 /= 32.0; m2 /= 32.0;
        feat[0] = m2 - m1;
        half_mags(xx, M1); half_mags(xx + 32, M2);
        double e1 = 0.0, e2 = 0.0, md = 0.0;
        int k1 = 0, k2 = 0;
        for (int j = 0; j < 6; j++) {
            e1 += M1[j] * M1[j]; e2 += M2[j] * M2[j];
            md += fabs(M2[j] - M1[j]);
            if (M1[j] > M1[k1]) k1 = j;
            if (M2[j] > M2[k2]) k2 = j;
        }
        e1 = sqrt(e1); e2 = sqrt(e2);
        feat[1] = log(e2 + 1e-6) - log(e1 + 1e-6);
        feat[2] = k1 > k2 ? k1 - k2 : k2 - k1;
        feat[3] = md / (e1 + e2 + 1e-6);
        feat[4] = log(M2[k1] + 1e-6) - log(M1[k1] + 1e-6);
        double sx = 0.0, st = 0.0, srr = 0.0, smx = 0.0;
        int pmax = 0;
        for (int t = 0; t < 64; t++) { sx += xx[t]; st += (t - 31.5) * xx[t]; }
        double slope = st / 20832.0, a = sx / 64.0 - slope * 31.5; /* 20832 = sum (t-31.5)^2 */
        for (int t = 0; t < 64; t++) {
            xx[t] = xx[t] - (a + slope * t);
            double ar = fabs(xx[t]); srr += ar;
            if (ar > smx) { smx = ar; pmax = t; }
        }
        feat[5] = smx;
        double rv = 0.0, rm = srr / 64.0;
        for (int t = 0; t < 64; t++) rv += (xx[t] - rm) * (xx[t] - rm);
        feat[6] = sqrt(rv / 63.0);
        feat[7] = rm;
        feat[8] = pmax / 63.0;
        double mxd = 0.0;
        for (int t = 0; t < 63; t++) { double d = fabs(xx[t + 1] - xx[t]); if (d > mxd) mxd = d; }
        feat[9] = mxd;
        for (int u = 0; u < H; u++) {
            double z = b1[u];
            for (int j = 0; j < F; j++) z += ((feat[j] - mu[j]) / (sd[j] == 0.0f ? 1.0f : sd[j])) * W1[(long)j * H + u];
            h[u] = z > 0.0 ? z : 0.0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += h[u] * W2[(long)u * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```