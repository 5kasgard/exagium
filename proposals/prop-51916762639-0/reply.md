```hypothesis
Family: label-rbf-landmark — kernel ridge regression with an RBF kernel evaluated at M Nystrom landmarks
(subset of training rows), one solve for all 10 classes via one-hot targets.

Why here: optdigits items are 64 ordinal bytes; after z-scoring, an RBF kernel on this 64-d space is near-ideal
(pixel counts 0..16, smooth class manifolds). Full kernel ridge on such data typically lands ~0.98, above
label-gbdt's 0.9791, while Nystrom with M=400 landmarks keeps training cheap (400x400 solve) and inference at
~26k flops + 400 exps per item, comparable to gbdt's 41743 Ir/item. All hyperparameters (gamma, lambda) are
chosen on the last 20% of train.in, then refit on all of train; fixed seed => byte-identical weights.

Failure mode: if grid-tuned dev-matched tuning accuracy (last 20% of train) stays below ~0.975 or inference
cost exceeds ~2x gbdt, the kernel view is not adding anything over boosted trees and the family should be
dropped.
```

```python
"""label-rbf-landmark: Nystrom RBF kernel ridge for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, single thread)
Weights: int32 magic 0x31564252, d, M, C; float32 gamma; float32 mu[d], sd[d];
float32 centers[M][d]; float32 A[M][C]. Score = exp(-gamma*||z-c_m||^2) . A[:,c]; argmax, first max wins."""
import json, struct, sys

import numpy as np

SEED, M_LM = 1, 400
GAMMAS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
LAMS = [1e-3, 1e-2, 1e-1, 1.0]
MAGIC = 0x31564252


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def fit(Z, y, lm_idx, gamma, lam, C):
    Cm = Z[lm_idx]
    d2 = (Z * Z).sum(1)[:, None] + (Cm * Cm).sum(1)[None, :] - 2.0 * Z @ Cm.T
    K = np.exp(-gamma * np.maximum(d2, 0.0))
    Kmm = K[lm_idx]
    Y = np.zeros((len(y), C), np.float64)
    Y[np.arange(len(y)), y] = 1.0
    A = np.linalg.solve(Kmm + lam * np.eye(len(lm_idx)), K.T @ Y)
    return Cm, A


def predict(Z, Cm, A, gamma):
    d2 = (Z * Z).sum(1)[:, None] + (Cm * Cm).sum(1)[None, :] - 2.0 * Z @ Cm.T
    return np.argmax(np.exp(-gamma * np.maximum(d2, 0.0)) @ A, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)

    cut = int(n * 0.8)  # tuning split = last 20% in file order
    Zall, mu, sd = standardize(X.astype(np.float64))
    Zf, yf = Zall[:cut], y[:cut]
    m = min(M_LM, cut)
    lm_t = np.sort(rng.choice(cut, size=m, replace=False))

    best, bg, bl = -1.0, GAMMAS[0], LAMS[0]
    for g in GAMMAS:
        Cm, A = fit(Zf, yf, lm_t, g, LAMS[0], C)  # placeholder to fix per-gamma loop
        for lam in LAMS:
            Cm, A = fit(Zf, yf, lm_t, g, lam, C)
            acc = float((predict(Zall[cut:], Cm, A, g) == y[cut:]).mean())
            if acc > best:
                best, bg, bl = acc, g, lam

    Zs = Zall
    lm = np.sort(rng.choice(n, size=min(M_LM, n), replace=False))
    Cm, A = fit(Zs, y, lm, bg, bl, C)
    M = len(lm)
    out = struct.pack("<4i", MAGIC, d, M, C)
    out += struct.pack("<f", bg)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Cm.astype("<f4").tobytes() + A.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf-landmark inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): i32 magic,d,M,C; f32 gamma; f32 mu[d], sd[d]; f32 centers[M][d]; f32 A[M][C].
 * Per item: z-score, squared distances to M centers, exp(-g*d2), score = K . A, argmax (first max wins). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0] != 0x52 || wb[1] != 0x42 || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, M, C;
    memcpy(&d, wb + 4, 4); memcpy(&M, wb + 8, 4); memcpy(&C, wb + 12, 4);
    float gamma; memcpy(&gamma, wb + 16, 4);
    if (d < 1 || d > 4096 || M < 1 || C < 1 || C > 256 || gamma <= 0.0f ||
        nw != 20L + 4L * (2L * d + (long)M * d + (long)M * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + d;
    const float *ctr = sd + d;
    const float *A = ctr + (long)M * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *K = malloc(sizeof(float) * M), *z = malloc(sizeof(float) * d), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = ((float)xi[j] - mu[j]) / sd[j];
        for (int m = 0; m < M; m++) {
            const float *c = ctr + (long)m * d;
            float s = 0.0f;
            for (int j = 0; j < d; j++) { float e = z[j] - c[j]; s += e * e; }
            K[m] = expf(-gamma * s);
        }
        for (int cc = 0; cc < C; cc++) sc[cc] = 0.0f;
        for (int m = 0; m < M; m++) {
            float km = K[m];
            const float *am = A + (long)m * C;
            for (int cc = 0; cc < C; cc++) sc[cc] += km * am[cc];
        }
        unsigned char best = 0;
        for (int cc = 1; cc < C; cc++) if (sc[cc] > sc[best]) best = (unsigned char)cc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```