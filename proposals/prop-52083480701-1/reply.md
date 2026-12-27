```hypothesis
Family: label-rff — Random Fourier Features (Rahimi & Recht 2007) approximating an RBF kernel, with a closed-form ridge head.
Why: the earlier record shows kernel-style similarity works here (knn 0.9718, krr 0.9916 but 1.6M Ir/item). RFF gives kernel-like accuracy with cheap inference: per-byte precomputed tables fold the z-scaling into the weights, so w·x is 64 vector adds, then D cosines and a D×C head. With D=256 this should land near gbdt cost (~25-35k Ir/item) while the RBF geometry on z-scored pixel counts should push accuracy past 0.979 toward ~0.985.
Settings (sigma, l2) are chosen on the card's tuning split (last 20% of train.in, file order) over a fixed deterministic grid, then retrained on all of train with a fixed seed — byte-identical reruns.
Falsified if: dev accuracy stays at or below label-gbdt's 0.9791 at comparable cost, or tuning picks edge-of-grid sigma (bandwidth mis-set for this scale).
```

```python
"""label-rff: Random Fourier Features + ridge head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features: z-score each byte, f = sqrt(2/D) * cos(W x + b), W ~ N(0, sigma^-2 I), b ~ U(0, 2pi).
Head: closed-form ridge to one-hot targets with bias. Weights fold scaling per byte into
tables so infer.c only adds table rows and evaluates cosf.
Format: int32 magic 0x52464631, d, D, C; float32 T[d][256][D] (byte value -> D contributions),
float32 phase[D], float32 W2[D][C], float32 b2[C]."""
import json, struct, sys

import numpy as np

SEED, D = 1, 256
GRID_SIGMA = (3.0, 6.0, 12.0, 24.0)
GRID_L2 = (1e-3, 1e-2, 1e-1)
MAGIC = 0x52464631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xr, mu, sd, sigma, W0, phase):
    Z = (Xr - mu) / sd
    return np.cos(Z @ (W0 / sigma) + phase) * math.sqrt(2.0 / D)


def ridge_fit(F, y, C, l2):
    n = F.shape[0]
    Fb = np.concatenate([F, np.ones((n, 1))], axis=1)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    A = Fb.T @ Fb
    A[np.arange(A.shape[0]), np.arange(A.shape[0])] += l2 * n
    Sol = np.linalg.solve(A, Fb.T @ Y)
    return Sol[:-1], Sol[-1]  # (D, C), (C,)


def predict(F, W2, b2):
    return np.argmax(F @ W2 + b2, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    W0 = rng.normal(0.0, 1.0, (d, D))
    phase = rng.uniform(0.0, 2.0 * np.pi, D)

    split = n - n // 5  # tuning split: last 20% in file order
    Xa, ya, Xt, yt = X[:split], y[:split], X[split:], y[split:]
    mu_a, sd_a = Xa.mean(0), Xa.std(0)
    sd_a[sd_a == 0] = 1.0

    best, best_cfg = -1.0, None
    for sigma in GRID_SIGMA:
        Fa = features(Xa.astype(np.float64), mu_a, sd_a, sigma, W0, phase)
        Ft = features(Xt.astype(np.float64), mu_a, sd_a, sigma, W0, phase)
        for l2 in GRID_L2:
            W2, b2 = ridge_fit(Fa, ya, C, l2)
            acc = float((predict(Ft, W2, b2) == yt).mean())
            if acc > best:
                best, best_cfg = acc, (sigma, l2)
    sigma, l2 = best_cfg

    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    F = features(X.astype(np.float64), mu, sd, sigma, W0, phase)
    W2, b2 = ridge_fit(F, y, C, l2)

    coef = (W0 / sigma) * (1.0 / sd)[:, None]          # d x D
    v = np.arange(256, dtype=np.float64)[:, None]      # 256 x 1
    T = (coef[:, None, :] * (v[None, :, :] - mu[:, None, None])).astype("<f4")
    out = struct.pack("<4i", MAGIC, d, D, C)
    out += T.tobytes()
    out += phase.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Reads int32 magic 0x52464631, d, D, C; float32 T[d][256][D], phase[D], W2[D][C], b2[C].
 * Per item: acc = sum_j T[j][x[j]] + phase; f = cosf(acc) * sqrt(2/D); score = W2^T f + b2;
 * output argmax class (first max wins) as one byte. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], D = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || D < 1 || D > 65536 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    if (nw != 16 + 4L * ((long)d * 256 * D + D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *phase = T + (long)d * 256 * D;
    const float *W2 = phase + D;
    const float *b2 = W2 + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)D);
    float *s = malloc(sizeof(float) * (size_t)C);
    if (!acc || !s) { fprintf(stderr, "oom\n"); return 3; }
    const float scale = sqrtf(2.0f / (float)D);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int32_t w = 0; w < D; w++) acc[w] = 0.0f;
        for (int32_t j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * D;
            for (int32_t w = 0; w < D; w++) acc[w] += t[w];
        }
        for (int32_t w = 0; w < D; w++) acc[w] = cosf(acc[w] + phase[w]) * scale;
        for (int32_t c = 0; c < C; c++) {
            float v = b2[c];
            const float *col = W2 + c;
            for (int32_t w = 0; w < D; w++) v += acc[w] * col[(long)w * C];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int32_t c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```