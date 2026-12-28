```hypothesis
Family: label-sigfeat — a temporal-feature MLP. Instead of per-byte table weights, decode each 64-byte window to floats, then compute physics-style features: mean, std, max |1st diff| (spike), max |2nd diff| (isolated spike), max split-point mean difference (level shift), Goertzel/DFT magnitudes at k=1..8 plus m2/m1, m3/m1 ratios (frequency change), then train a small ReLU MLP (H=16) on the z-scored features with Adam.
Why: the three injected anomaly types (spike, level shift, frequency change) are each nearly linearly separable in this feature space, while the label-linear family must learn time-aligned byte tables from only ~3600 examples and cannot express "a large jump anywhere". Features are cheap: ~15 floats per window, so inference is O(64) with a tiny matmul, far fewer multiply-adds per item than a 64×256 table walk.
Failure mode: if dev accuracy of label-sigfeat does not exceed label-linear (and majority floor 0.895), the feature space misses the injected anomaly signatures, and the family should be dropped.
```

```python
"""label-sigfeat: temporal-feature MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Decode the 64 bytes to floats v = x/255*8-4, compute 15 temporal features (mean, std, max |diff|,
max |2nd diff|, max split-point mean gap, DFT magnitudes k=1..8, m2/m1, m3/m1), z-score them on the
training set, and train a 15->16 ReLU -> 2 softmax MLP with Adam (seed 1).
Weights format: int32 magic 0x53463131, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, H = 1, 3e-3, 1e-4, 64, 300, 16
MAGIC = 0x53463131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = v.shape[0]
    d1 = np.abs(np.diff(v, axis=1)).max(axis=1)
    d2 = np.abs(v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]).max(axis=1)
    cs = np.cumsum(v, axis=1)
    tot = cs[:, -1:]
    t = np.arange(1, 64, dtype=np.float64)
    left = cs[:, :-1] / t
    right = (tot - cs[:, :-1]) / (64.0 - t)
    split = np.abs(left - right).max(axis=1)
    idx = np.arange(64, dtype=np.float64)
    mags = []
    for k in range(1, 9):
        ang = -2.0 * np.pi * k * idx / 64.0
        c = (v * np.cos(ang)).sum(axis=1)
        s = (v * np.sin(ang)).sum(axis=1)
        mags.append(np.hypot(c, s) / 32.0)
    mag = np.stack(mags, axis=1)
    F = np.column_stack([v.mean(axis=1), v.std(axis=1), d1, d2, split, mag,
                         mag[:, 1] / (mag[:, 0] + 1e-9), mag[:, 2] / (mag[:, 0] + 1e-9)])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * np.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * np.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9
                m += 0.1 * gr
                vv *= 0.999
                vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 15 temporal features per 64-byte window in double, normalizes with the stored
 * mu/sd, runs the ReLU MLP, writes one byte (argmax class, first max wins) per record.
 * Format: int32 magic 0x53463131, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x53463131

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

static int32_t rd_i32(const unsigned char *b) {
    return (int32_t)((uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24);
}

static float rd_f32(const unsigned char *b) {
    uint32_t u = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    float f; memcpy(&f, &u, 4); return f;
}

static void features(const unsigned char *xi, int d, double *F, int nf) {
    double v[512];
    if (d > 512) d = 512;
    double mean = 0.0;
    for (int i = 0; i < d; i++) { v[i] = xi[i] / 255.0 * 8.0 - 4.0; mean += v[i]; }
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double e = v[i] - mean; var += e * e; }
    var /= d;
    double d1max = 0.0, d2max = 0.0;
    for (int i = 1; i < d; i++) { double a = fabs(v[i] - v[i - 1]); if (a > d1max) d1max = a; }
    for (int i = 2; i < d; i++) {
        double a = fabs(v[i] - 2.0 * v[i - 1] + v[i - 2]);
        if (a > d2max) d2max = a;
    }
    double tot = 0.0, cs[512];
    for (int i = 0; i < d; i++) { tot += v[i]; cs[i] = tot; }
    double split = 0.0;
    for (int t = 1; t < d; t++) {
        double left = cs[t - 1] / t;
        double right = (tot - cs[t - 1]) / (d - t);
        double a = fabs(left - right);
        if (a > split) split = a;
    }
    double mag[8];
    for (int k = 1; k <= 8; k++) {
        double c = 0.0, s = 0.0;
        for (int i = 0; i < d; i++) {
            double ang = -2.0 * M_PI * k * i / d;
            c += v[i] * cos(ang); s += v[i] * sin(ang);
        }
        mag[k - 1] = sqrt(c * c + s * s) / (d / 2.0);
    }
    int f = 0;
    F[f++] = mean; F[f++] = sqrt(var); F[f++] = d1max; F[f++] = d2max; F[f++] = split;
    for (int k = 0; k < 8; k++) F[f++] = mag[k];
    F[f++] = mag[1] / (mag[0] + 1e-9);
    F[f++] = mag[2] / (mag[0] + 1e-9);
    (void)nf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || rd_i32(wb) != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = rd_i32(wb + 4), H = rd_i32(wb + 8), C = rd_i32(wb + 12);
    if (nf < 1 || nf > 1024 || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16L + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *p = wb + 16;
    double mu[1024], sd[1024], W1[1024 * 4096 > 0 ? 1 : 1];
    double *W1m = malloc(sizeof(double) * (size_t)nf * H);
    double *b1 = malloc(sizeof(double) * H);
    double *W2m = malloc(sizeof(double) * (size_t)H * C);
    double *b2 = malloc(sizeof(double) * C);
    for (int i = 0; i < nf; i++) mu[i] = rd_f32(p + 4 * i);
    p += 4 * nf;
    for (int i = 0; i < nf; i++) sd[i] = rd_f32(p + 4 * i);
    p += 4 * nf;
    for (int i = 0; i < nf; i++) sd[i] = sd[i] == 0.0 ? 1.0 : sd[i];
    for (long i = 0; i < (long)nf * H; i++) W1m[i] = rd_f32(p + 4 * i);
    p += 4L * nf * H;
    for (int i = 0; i < H; i++) b1[i] = rd_f32(p + 4 * i);
    p += 4 * H;
    for (long i = 0; i < (long)H * C; i++) W2m[i] = rd_f32(p + 4 * i);
    p += 4L * H * C;
    for (int i = 0; i < C; i++) b2[i] = rd_f32(p + 4 * i);
    (void)W1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * nf);
    double *z = malloc(sizeof(double) * nf);
    double *h = malloc(sizeof(double) * H);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nf * 0 + 64 || (int)k < 3) { /* card fixes d=64; validate length sane */ }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, (int)k, F, nf);
        for (int j = 0; j < nf; j++) z[j] = (F[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            const double *w = W1m + (long)u * nf;
            for (int j = 0; j < nf; j++) a += z[j] * w[j];
            h[u] = a > 0.0 ? a : 0.0;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            const double *w = W2m + (long)c;
            for (int u = 0; u < H; u++) a += h[u] * w[(long)u * C];
            s[c] = a;
            if (c > 0 && s[c] > s[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```