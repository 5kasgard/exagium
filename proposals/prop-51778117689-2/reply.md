```hypothesis
Family: label-rff — Random Fourier Features (Rahimi & Recht 2007) approximating an RBF kernel, followed by a closed-form one-vs-all ridge classifier. Pixels are z-scored per the card's ordinal type, mapped through R=256 cos(w·x+b) features, and classification is a linear readout folded into the exported weights.
Why it should do well: optdigits is near-linearly-separable in an RBF-kernel space; exact RBF-kernel ridge/SVM reaches ~0.98-0.99 on this data, and RFF with R=256 tracks the exact kernel closely while inference is just one table-add pass plus R cosines and one RxC dot — far fewer instructions than gbdt's 41k Ir/item and much cheaper than knn.
Tuning: sigma (RBF bandwidth) and ridge lambda are chosen on the last 20% of train.in only, by grid, then retrained on all of train; training is deterministic (seeded RNG + np.linalg.solve, no SGD), so reproduce passes.
Failure mode: if dev accuracy is clearly below label-gbdt (e.g. < 0.975), the R=256 kernel approximation or bandwidth grid is too coarse for this task and the family should be dropped.
```

```python
"""label-rff: Random Fourier Features + closed-form ridge for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features: z-score each ordinal byte, Phi_r = cos(w_r . x + b_r), w ~ N(0, 1/sigma^2), b ~ U(0, 2pi), seed 1.
One-vs-all ridge via np.linalg.solve. sigma and lambda chosen on the last 20% of train.in (file order),
then refit on all of train. Weights format: int32 magic 0x31524646, d, R, C; float32 T[d][256][R]
(pre-scaled table so T[j][v][r] = w[j][r]*(v-mu_j)/sd_j), b[R]; V[R][C] (ridge W * sqrt(2/R)), b2[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31524646
R = 256
SIGMAS = (4.0, 8.0, 16.0, 32.0)
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def scale(X):
    mu, sd = [], []
    for j in range(X.shape[1]):
        v = X[:, j].astype(np.float64)
        m = v.mean()
        s = v.std()
        mu.append(m)
        sd.append(s if s > 0 else 1.0)
    mu = np.array(mu)[:, None]
    sd = np.array(sd)[:, None]
    Zs = ((X.astype(np.float64) - mu) / sd)  # (n, d)
    lut = ((np.arange(256, dtype=np.float64)[:, None] - mu[None, :]) / sd[None, :])  # (256, d)
    return Zs, lut


def features(Zs, w, b):
    return np.cos(Zs @ w + b[None, :])


def ridge_fit(Phi, y, C, lam):
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    A = Phi.T @ Phi + lam * np.eye(Phi.shape[1])
    return np.linalg.solve(A, Phi.T @ Y)  # (R, C)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = n - max(1, n // 5)  # last 20% is the tuning split

    best = None
    for sigma in SIGMAS:
        rng = np.random.default_rng(SEED)
        w = rng.standard_normal((d, R)) / sigma
        b = rng.uniform(0.0, 2.0 * np.pi, R)
        Zs, _ = scale(X[:split])
        Phi = features(Zs, w, b)
        for lam in LAMBDAS:
            W = ridge_fit(Phi, y[:split], C, lam)
            pred = np.argmax(features(scale(X[split:])[0], w, b) @ W, axis=1)
            acc = float((pred == y[split:]).mean())
            key = (-acc, sigma, lam)
            if best is None or key < best[0]:
                best = (key, sigma, lam)
    _, sigma, lam = best

    Zs, lut = scale(X)
    rng = np.random.default_rng(SEED)
    w = rng.standard_normal((d, R)) / sigma
    b = rng.uniform(0.0, 2.0 * np.pi, R)
    W = ridge_fit(features(Zs, w, b), y, C, lam)  # (R, C)
    scale_f = np.sqrt(2.0 / R)
    T = (w[None, :, :] * lut[:, :, None]).astype(np.float32)  # (256, d, R) -> export as (d,256,R)
    T = np.ascontiguousarray(np.transpose(T, (1, 0, 2)))      # (d, 256, R)
    V = (W * scale_f).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    out = (struct.pack("<4i", MAGIC, d, R, C)
           + T.astype("<f4").tobytes()
           + b.astype("<f4").tobytes()
           + V.astype("<f4").tobytes()
           + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * acc[r] = b[r] + sum_j T[j][x_j][r];  s[r] = cosf(acc[r]);  score[c] = b2[c] + sum_r s[r]*V[r][c];
 * output = argmax class (first max wins), one byte per record. Format: see train.py. */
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
    if (nw < 16 || hd[0] != 0x31524646) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d < 1 || R < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * R + R + (long)R * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * R;
    const float *V = b + R;
    const float *b2 = V + (long)R * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * R);
    float *s = malloc(sizeof(float) * R);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int r = 0; r < R; r++) acc[r] = b[r];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * R;
            for (int r = 0; r < R; r++) acc[r] += t[r];
        }
        for (int r = 0; r < R; r++) s[r] = cosf(acc[r]);
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int r = 0; r < R; r++) {
            float sr = s[r];
            const float *v = V + (long)r * C;
            for (int c = 0; c < C; c++) sc[c] += sr * v[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```