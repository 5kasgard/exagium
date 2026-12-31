```hypothesis
Family: label-rff — Random Fourier Features (Rahimi & Recht 2007) + regularized least squares, for label tasks with fixed-size byte items.
Why: exact kernel ridge is the measured accuracy king here (0.9916) but costs ~1.6M Ir/item; an RBF-SVM/RFF classifier approximates that kernel with R=128 random cosines, so inference is one 64×128 dot product plus cosines plus a 128×10 readout — about 10–25k Ir/item, under label-gbdt's 41743, while keeping near-kernel accuracy (optdigits RBF-SVM ~0.98+). Standardize bytes with train mean/std, tune bandwidth gamma and L2 only on the card's tuning split (last 20% of train.in, file order), then refit on all of train; fully closed-form and seeded, so two runs are byte-identical.
Weights: magic RFF1, d, R, C; float32 mean[d], sd[d], b[R], Omega[R*d], W[R*C], bias[C]; infer.c validates the exact size.
What would show it fails: dev accuracy at or below label-linear (0.9613) or clearly under label-gbdt (0.9791) at comparable cost — meaning R=128 approximates the RBF kernel too coarsely here; raising R would trade away the cost advantage.
```

```python
"""label-rff: Random Fourier Features + ridge for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread, closed form)
Bytes are z-scored per feature (train stats), mapped with R=128 cos(w.x + b), w ~ N(0, gamma*I) in standardized
space, then a ridge readout to C classes. gamma and L2 are picked on the tuning split (last 20% of train.in in
file order), then the model is refit on all of train. Weights: int32 magic 0x31464652, d, R, C; float32
mean[d], sd[d], b[R], Omega[R*d], W[R*C], bias[C]; infer computes s = bias + W' cos(Omega xhat + b), argmax."""
import json, math, struct, sys

import numpy as np

SEED, R = 1, 128
GAMMAS = (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0)
LAMBDAS = (1e-3, 1e-2, 1e-1)
MAGIC = 0x31464652


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X):
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    return ((X - mu) / sd).astype(np.float32), mu, sd


def fit(Z, y, C, gamma, lam):
    d = Z.shape[1]
    rng = np.random.default_rng(SEED)
    Om = rng.normal(0.0, math.sqrt(gamma), (R, d)).astype(np.float32)
    bb = rng.uniform(0.0, 2.0 * math.pi, R).astype(np.float32)
    F = np.cos(Z @ Om.T + bb)
    F1 = np.concatenate([F, np.ones((Z.shape[0], 1), np.float32)], axis=1)
    Y = np.zeros((Z.shape[0], C), np.float64)
    Y[np.arange(Z.shape[0]), y] = 1.0
    A = F1.T @ F1 + lam * np.eye(R + 1)
    Ws = np.linalg.solve(A, F1.T @ Y)          # (R+1, C)
    W = (Ws[:R] / math.sqrt(R)).astype(np.float32)
    bias = Ws[R].astype(np.float32)
    return Om, bb, W, bias


def accuracy(Z, y, C, Om, bb, W, bias):
    S = np.cos(Z @ Om.T + bb) @ W + bias
    return float((S.argmax(axis=1) == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Z, mu, sd = standardize(X)
    n = Z.shape[0]
    n_tune = int(round(0.2 * n))
    Ztr, ytr = Z[:n - n_tune], y[:n - n_tune]
    Ztu, ytu = Z[n - n_tune:], y[n - n_tune:]

    best = None
    for gamma in GAMMAS:
        for lam in LAMBDAS:
            Om, bb, W, bias = fit(Ztr, ytr, C, gamma, lam)
            acc = accuracy(Ztu, ytu, C, Om, bb, W, bias)
            if best is None or acc > best[0]:
                best = (acc, gamma, lam)
    gamma, lam = best[1], best[2]
    Om, bb, W, bias = fit(Z, y, C, gamma, lam)   # refit on all of train

    out = struct.pack("<4i", MAGIC, d, R, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += bb.astype("<f4").tobytes() + Om.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff: ./infer weights.bin in.rec N
 * s_c = bias[c] + sum_r W[r][c] * cos(sum_j Omega[r][j]*(x[j]-mean[j])/sd[j] + b[r]);
 * output byte = argmax, first max wins. Format: see train.py. */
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
    if (nw < 16 || hd[0] != 0x31464652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d < 1 || d > 65536 || R < 1 || R > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + R + (long)R * d + (long)R * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + d, *bb = sd + d;
    const float *Om = bb + R, *W = Om + (long)R * d, *bias = W + (long)R * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    float *ph = malloc(sizeof(float) * R);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int r = 0; r < R; r++) {
            float dot = bb[r];
            const float *o = Om + (long)r * d;
            for (int j = 0; j < d; j++)
                dot += o[j] * ((float)xi[j] - mu[j]) / sd[j];
            ph[r] = cosf(dot);
        }
        for (int c = 0; c < C; c++) s[c] = bias[c];
        for (int r = 0; r < R; r++) {
            float p = ph[r];
            const float *wr = W + (long)r * C;
            for (int c = 0; c < C; c++) s[c] += p * wr[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```