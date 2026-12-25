```hypothesis
Family: label-specmlp — a small MLP over engineered spectral/shape features (not a per-byte table family).
Anomalies here are structured events: spikes produce huge first/second differences, level shifts show as a
first-half vs second-half mean gap, frequency changes move sinusoid energy to higher DFT bins. A per-byte
linear model must learn these temporal patterns through 64×C weights and cannot capture spectral energy
redistribution; fixed features expose each anomaly type along (near-)linear directions, so a tiny MLP
(24 ReLU units) on ~27 features should beat label-linear on dev accuracy. Cost: ~1.1k trig-table MACs plus
a 27→24→2 MLP per item, comparable to or below table inference.
Falsification: if dev accuracy <= label-linear's, or features are uninformative (validation accuracy near
the 0.895 majority floor), the feature set does not capture the anomaly modes and the family fails.
Determinism: fixed seed 7, single-threaded numpy, byte-identical weights on retrain (no rng in feature path).
```

```python
"""label-specmlp: MLP over engineered spectral/shape features for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features (per 64-byte window, decoded v = x*8/255 - 4):
  max|d1|, mean|d1|, std(d1), max|d2|, std(d2), max|resid|, std(resid)  (d1/d2 = 1st/2nd differences,
  resid = v minus centered 9-sample moving mean),
  DFT magnitudes of v at k=1..10 (/32), of d1 at k=1..8 (/31.5),
  mean(v[0:16]) - mean(v[48:64]), std(v).
Weights file: int32 magic 0x53504631, F, H, C, D(=64); float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x53504631
D, H, SEED = 64, 24, 7
LR, L2, BATCH, EPOCHS, POSW = 3e-3, 1e-4, 64, 100, 2.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n = X.shape[0]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    c = np.zeros((n, D + 1))
    c[:, 1:] = np.cumsum(v, axis=1)
    idx = np.arange(D)
    lo, hi = np.maximum(idx - 4, 0), np.minimum(idx + 5, D)
    r = v - (c[:, hi] - c[:, lo]) / (hi - lo)
    t = np.arange(D)
    mv = [np.sqrt((v @ np.cos(2 * np.pi * k * t / D)) ** 2 + (v @ np.sin(2 * np.pi * k * t / D)) ** 2) / 32.0
          for k in range(1, 11)]
    t1 = np.arange(D - 1)
    md = [np.sqrt((d1 @ np.cos(2 * np.pi * k * t1 / (D - 1))) ** 2 + (d1 @ np.sin(2 * np.pi * k * t1 / (D - 1))) ** 2)
          / ((D - 1) / 2.0) for k in range(1, 9)]
    f25 = v[:, :16].mean(1) - v[:, 48:].mean(1)
    f26 = v.std(1)
    return np.column_stack([np.abs(d1).max(1), np.abs(d1).mean(1), d1.std(1),
                            np.abs(d2).max(1), d2.std(1),
                            np.abs(r).max(1), r.std(1)] + mv + md + [f25, f26]).astype(np.float64)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = len(y)
    sw = np.where(y == 1, POSW, 1.0).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F.shape[1], H)) * math.sqrt(6.0 / F.shape[1])).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, w = Z[idx], y[idx], sw[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            sc = h @ W2 + b2
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * w[:, None] / w.sum()).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [(z * w[:, None]).T @ gh + L2 * W1, (gh * w[:, None]).sum(0),
                     (h * w[:, None]).T @ g + L2 * W2, (g * w[:, None]).sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, F.shape[1], H, C, D)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specmlp inference: ./infer weights.bin in.rec N
 * Recomputes the engineered spectral/shape features (see train.py) per 64-byte record, then a
 * feature-standardising ReLU MLP. Output: one byte per record, the argmax class (first max wins).
 * Format: int32 magic 0x53504631, F, H, C, D; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAGIC 0x53504631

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

static double cosv[10][D], sinv[10][D], cosd[8][D - 1], sind[8][D - 1];

static void init_tables(void) {
    for (int k = 1; k <= 10; k++)
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * k * i / D;
            cosv[k - 1][i] = cos(a); sinv[k - 1][i] = sin(a);
        }
    for (int k = 1; k <= 8; k++)
        for (int i = 0; i < D - 1; i++) {
            double a = 2.0 * M_PI * k * i / (D - 1);
            cosd[k - 1][i] = cos(a); sind[k - 1][i] = sin(a);
        }
}

static void features(const unsigned char *x, double *f) {
    double v[D], d1[D - 1], d2[D - 2], r[D];
    for (int i = 0; i < D; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    for (int i = 0; i < D; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 5 > D ? D : i + 5;
        double s = 0;
        for (int j = lo; j < hi; j++) s += v[j];
        r[i] = v[i] - s / (hi - lo);
    }
    double mx1 = 0, ma1 = 0, m1 = 0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(d1[i]); if (a > mx1) mx1 = a; ma1 += a; m1 += d1[i]; }
    ma1 /= D - 1; m1 /= D - 1;
    double s1 = 0;
    for (int i = 0; i < D - 1; i++) { double e = d1[i] - m1; s1 += e * e; }
    f[0] = mx1; f[1] = ma1; f[2] = sqrt(s1 / (D - 1));
    double mx2 = 0, m2 = 0;
    for (int i = 0; i < D - 2; i++) { double a = fabs(d2[i]); if (a > mx2) mx2 = a; m2 += d2[i]; }
    m2 /= D - 2;
    double s2 = 0;
    for (int i = 0; i < D - 2; i++) { double e = d2[i] - m2; s2 += e * e; }
    f[3] = mx2; f[4] = sqrt(s2 / (D - 2));
    double mxr = 0, mr = 0;
    for (int i = 0; i < D; i++) { double a = fabs(r[i]); if (a > mxr) mxr = a; mr += r[i]; }
    mr /= D;
    double sr = 0;
    for (int i = 0; i < D; i++) { double e = r[i] - mr; sr += e * e; }
    f[5] = mxr; f[6] = sqrt(sr / D);
    for (int k = 0; k < 10; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < D; i++) { re += v[i] * cosv[k][i]; im += v[i] * sinv[k][i]; }
        f[7 + k] = sqrt(re * re + im * im) / 32.0;
    }
    for (int k = 0; k < 8; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < D - 1; i++) { re += d1[i] * cosd[k][i]; im += d1[i] * sind[k][i]; }
        f[17 + k] = sqrt(re * re + im * im) / 31.5;
    }
    double m01 = 0, m48 = 0, mv = 0;
    for (int i = 0; i < 16; i++) m01 += v[i];
    for (int i = 48; i < D; i++) m48 += v[i];
    f[25] = m01 / 16.0 - m48 / 16.0;
    for (int i = 0; i < D; i++) mv += v[i];
    mv /= D;
    double sv = 0;
    for (int i = 0; i < D; i++) { double e = v[i] - mv; sv += e * e; }
    f[26] = sqrt(sv / D);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, &(int32_t){MAGIC}, 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[5];
    memcpy(hd, wb, 20);
    int F = hd[1], H = hd[2], C = hd[3], dim = hd[4];
    if (F != 27 || C < 1 || C > 256 || dim != D || H < 1 ||
        nw != 20 + 4L * (F + F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 20), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    init_tables();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    double *hid = malloc(sizeof(double) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, fv);
        for (int j = 0; j < F; j++) fv[j] = (fv[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += fv[j] * W1[(long)j * H + u];
            hid[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += (float)(hid[u] * W2[(long)u * C + c]);
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```