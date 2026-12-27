```hypothesis
Family: label-ny-ridge — multinomial kernel ridge regression with a Nyström low-rank RBF approximation.
Why it should do well: the earlier record shows RBF-style kernel methods are the strongest signal on this task
(krr: 0.9916, best ever; poly: 0.9895), but full kernel inference costs ~1.6M Ir/item. A fixed dictionary of
~400 training points as RBF centers keeps most of that accuracy while inference drops to one 64-dim dot per
center plus a 400x10 dot: ~26k Ir/item, cheaper than label-gbdt (41.7k) and far cheaper than krr.
All settings (gamma, lambda) are chosen on the card's tuning split (last 20% of train.in, file order), then
refit on all of train; center selection is a deterministic stride subsample, so training is reproducible.
Failure signature: if dev accuracy lands near or below label-mlp16 (0.977) at this cost, the Nyström
dictionary is too coarse and the family does not beat the incumbent; if tuning accuracy is flat across the
gamma grid, the kernel scale is wrong and the approach should be abandoned.
```

```python
"""label-ny-ridge: multinomial kernel ridge with Nyström RBF centers for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed-free stride sampling)
Pixels are z-scored per feature. RBF kernel exp(-gamma*||z-c||^2/d). gamma and lambda are chosen on the
tuning split (last 20% of train.in in file order), then the model is refit on all of train.
Weights format: int32 magic 0x524E5931, d, M, C; float32 mu[d], sd[d], gamma, ybar[C],
centers[M][d], c2[M], A[M][C]. Prediction: k_m = exp(-gamma*(||xs||^2 - 2 xs.c_m + c2_m)/d),
score_c = ybar_c + sum_m k_m A[m][c], argmax (first max wins)."""
import json, struct, sys

import numpy as np

MAGIC = 0x524E5931
M = 400
GAMMAS = [0.5, 1.0, 2.0, 4.0, 8.0]
LAMS = [0.01, 0.1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rbf(A, B, gamma, d):
    a2 = (A * A).sum(1)[:, None]
    b2 = (B * B).sum(1)[None, :]
    D = a2 + b2 - 2.0 * (A @ B.T)
    return np.exp(-gamma * np.maximum(D, 0.0) / d)


def fit(Zf, yf, gamma, lam, d, C):
    n = len(Zf)
    m = min(M, n)
    idx = np.unique(np.linspace(0, n - 1, m).astype(np.int64))
    Cs = Zf[idx]
    Y = np.zeros((n, C))
    Y[np.arange(n), yf] = 1.0
    ybar = Y.mean(0)
    K = rbf(Cs, Cs, gamma, d)
    A = np.linalg.solve(K + lam * np.eye(len(idx)), Y - ybar)
    return Cs, A, ybar


def predict(Ze, Cs, A, ybar, gamma, d):
    return rbf(Ze, Cs, gamma, d) @ A + ybar


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    mu = X.mean(0).astype(np.float64)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd

    t0 = int(n * 0.8)  # tuning split: last 20% of train.in in file order
    Zt, yt = Z[:t0], y[:t0]
    Zv, yv = Z[t0:], y[t0:]
    best, bg, bl = -1.0, GAMMAS[0], LAMS[0]
    for g in GAMMAS:
        for lam in LAMS:
            Cs, A, ybar = fit(Zt, yt, g, lam, d, C)
            acc = float((predict(Zv, Cs, A, ybar, g, d).argmax(1) == yv).mean())
            if acc > best:
                best, bg, bl = acc, g, lam

    Cs, A, ybar = fit(Z, y, bg, bl, d, C)
    m = len(Cs)
    c2 = (Cs * Cs).sum(1)
    out = struct.pack("<4i", MAGIC, d, m, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += struct.pack("<f", bg)
    out += ybar.astype("<f4").tobytes()
    out += Cs.astype("<f4").tobytes() + c2.astype("<f4").tobytes()
    out += A.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ny-ridge: ./infer weights.bin in.rec N
 * Multinomial Nyström RBF kernel ridge. Format (see train.py): int32 magic,d,M,C; float32 mu[d],sd[d],
 * gamma, ybar[C], centers[M][d], c2[M], A[M][C]. Output record: one byte, argmax class (first max wins). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, m, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&m, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x524E5931 || d < 1 || m < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long want = 16 + 4L * (2L * d + 1 + C + (long)m * d + m + (long)m * C);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + d, *g = sd + d, *ybar = g + 1;
    const float *ct = ybar + C, *c2 = ct + (long)m * d, *A = c2 + m;
    float gamma = *g, inv = 1.0f / (float)d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xs = malloc(sizeof(float) * d), *kern = malloc(sizeof(float) * m), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float x2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = ((float)xi[j] - mu[j]) / sd[j];
            xs[j] = v; x2 += v * v;
        }
        for (int c = 0; c < C; c++) s[c] = ybar[c];
        for (int q = 0; q < m; q++) {
            const float *cm = ct + (long)q * d;
            float dot = 0.0f;
            for (int j = 0; j < d; j++) dot += xs[j] * cm[j];
            float dd = x2 - 2.0f * dot + c2[q];
            if (dd < 0.0f) dd = 0.0f;
            float kv = expf(-gamma * dd * inv);
            const float *a = A + (long)q * C;
            for (int c = 0; c < C; c++) s[c] += kv * a[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```