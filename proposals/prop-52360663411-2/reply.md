```hypothesis
Family "feat-mlp-as": a hand-crafted spectral/statistical feature extractor + small ReLU MLP. Each 64-sample window is decoded to floats, mean-centered, and reduced to 11 physical features that directly match the three anomaly types: per-bin DFT amplitudes at k=1,2,3 and total band energy k=4..15 (frequency changes move power across bins), max first/second differences and max |z| (spikes), half-window mean shift (level shifts), plus residual RMS after projecting out the top-3 sinusoids, std, and kurtosis. Features are standardized with training-set stats; a tiny 16-hidden-unit MLP is trained with Adam. This should beat the raw-byte table/linear families because the anomalies are defined in signal space, and 11 standardized features are far easier to separate than 64 byte values through a linear map. All DFT bins use a single 64-entry cos/sin table with modular indexing, so infer cost stays low (a few hundred arithmetic ops plus a 11x16x2 forward pass). A dev accuracy at or below label-linear, or a large feature/weight mismatch between train and infer, would show the family does not work.
```

```python
"""feat-mlp-as: spectral/statistical features + small ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1)
Weights: int32 magic 0x41535031, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 16, 3e-3, 1e-4, 64, 200
D = 64
J = np.arange(D)
CT = np.cos(2 * math.pi * J / D)
ST = np.sin(2 * math.pi * J / D)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    """V: (n, 64) float64 decoded samples -> (n, F) features."""
    z = V - V.mean(axis=1, keepdims=True)
    n = len(z)
    sd = z.std(axis=1)
    amps = []
    acc_hf = np.zeros(n)
    r = z.copy()
    for k in range(1, 16):
        ck, sk = CT[(k * J) % D], ST[(k * J) % D]
        a = z @ ck
        b = z @ sk
        p = a * a + b * b
        if k <= 3:
            amps.append(2.0 * np.sqrt(p) / D)
            r -= a[:, None] * ck + b[:, None] * sk
        else:
            acc_hf += p
    hf = 2.0 * np.sqrt(acc_hf) / D
    d1 = np.abs(np.diff(z, axis=1)).max(axis=1)
    d2 = np.abs(np.diff(z, 2, axis=1)).max(axis=1)
    lev = np.abs(z[:, :32].mean(1) - z[:, 32:].mean(1))
    re = np.sqrt((r * r).mean(axis=1))
    mx = np.abs(z).max(axis=1)
    sds = np.where(sd > 0, sd, 1.0)
    kurt = ((z / sds[:, None]) ** 4).mean(axis=1)
    F = [sd, amps[0], amps[1], amps[2], hf, d1, d2, lev, re, mx, kurt]
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = features(V)
    n, K = F.shape
    mu, s = F.mean(0), F.std(0)
    s = np.where(s > 0, s, 1.0)
    Z = ((F - mu) / s).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st_ in range(0, n, BATCH):
            idx = order[st_:st_ + BATCH]
            zb, yy = Z[idx], y[idx]
            a = zb @ W1 + b1
            hact = np.maximum(a, 0)
            S = hact @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [zb.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41535031, K, H, C)
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp-as infer: ./infer weights.bin in.rec N
 * Features identical to train.py (double precision, shared 64-entry cos/sin table with
 * modular indexing), then 11->16 ReLU -> 2 softmax forward pass. Output: one byte per item. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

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

static double CT[D], ST[D];

static void feat(const unsigned char *xb, double *f) {
    double v[D], z[D], r[D], mean = 0.0, var = 0.0, hf = 0.0;
    for (int j = 0; j < D; j++) { v[j] = xb[j] * 8.0 / 255.0 - 4.0; mean += v[j]; }
    mean /= D;
    for (int j = 0; j < D; j++) { z[j] = v[j] - mean; var += z[j] * z[j]; r[j] = z[j]; }
    var /= D;
    double sd = sqrt(var);
    int fi = 0;
    f[fi++] = sd;
    for (int k = 1; k <= 15; k++) {
        double a = 0.0, b = 0.0;
        for (int j = 0; j < D; j++) {
            int m = (k * j) & (D - 1);
            a += z[j] * CT[m]; b += z[j] * ST[m];
        }
        double p = a * a + b * b;
        if (k <= 3) {
            f[fi++] = 2.0 * sqrt(p) / D;
            for (int j = 0; j < D; j++) {
                int m = (k * j) & (D - 1);
                r[j] -= a * CT[m] + b * ST[m];
            }
        } else hf += p;
    }
    f[fi++] = 2.0 * sqrt(hf) / D;
    double d1 = 0.0, d2 = 0.0;
    for (int j = 0; j + 1 < D; j++) { double t = fabs(z[j + 1] - z[j]); if (t > d1) d1 = t; }
    for (int j = 0; j + 2 < D; j++) { double t = fabs(z[j + 2] - 2.0 * z[j + 1] + z[j]); if (t > d2) d2 = t; }
    f[fi++] = d1; f[fi++] = d2;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < 32; j++) { m1 += z[j]; m2 += z[j + 32]; }
    f[fi++] = fabs(m1 / 32.0 - m2 / 32.0);
    double e = 0.0;
    for (int j = 0; j < D; j++) e += r[j] * r[j];
    f[fi++] = sqrt(e / D);
    double mx = 0.0, ku = 0.0, s2 = sd > 0 ? sd : 1.0;
    for (int j = 0; j < D; j++) {
        double t = fabs(z[j]); if (t > mx) mx = t;
        double u = z[j] / s2; ku += u * u * u * u;
    }
    f[fi++] = mx; f[fi++] = ku / D;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    for (int j = 0; j < D; j++) { CT[j] = cos(2.0 * M_PI * j / D); ST[j] = sin(2.0 * M_PI * j / D); }
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ASP1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[3];
    memcpy(hd, wb + 4, 12);
    int F = hd[0], H = hd[1], C = hd[2];
    if (F < 1 || F > 1024 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != (long)(16 + 4 * (2 * F + (long)F * H + H + (long)H * C + C))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *s = mu + F;
    const float *W1 = s + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[1024];
    float h[4096], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feat(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += ((f[j] - (double)mu[j]) / (double)s[j]) * W1[(long)j * H + u];
            h[u] = a > 0.0f ? (float)a : 0.0f;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            double t = b2[c];
            for (int u = 0; u < H; u++) t += h[u] * W2[(long)u * C + c];
            sc[c] = (float)t;
            if (c > 0 && sc[c] > sc[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```