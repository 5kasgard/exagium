```hypothesis
Family: label-krr-nys — subspace kernel ridge regression with an RBF kernel over the raw 64-byte pixel
vectors. Centers are a fixed stride subsample of the training items (no RNG), pixels are exact uint8 so
inference kernels are computed exactly, alpha is solved in float64 and stored float32.
Why it should do well: RBF-KRR is a strong classifier on optdigits (earlier full KRR reached 0.9916),
and the Nyström subspace keeps most of that accuracy while inference costs only m*(64 subs/mults + 1 exp
+ C mults) per item, ~10x cheaper than full KRR and competitive with label-gbdt at clearly higher accuracy.
Gamma, lambda and m are chosen on the tuning split (last 20% of train.in), then refit on all of train.
Falsification: if tuned subspace KRR lands at or below label-gbdt's 0.9791 on dev, or its cost per item
explodes past ~500k Ir/item without an accuracy gain, the family does not pay for itself here.
```

```python
"""label-krr-nys: subspace (Nyström) kernel ridge regression for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single process)
RBF kernel k(x,c)=exp(-g*||x-c||^2) on raw bytes; centers = fixed stride subsample of training items.
Hyperparameters (gamma, lambda, m) chosen on the tuning split = last 20% of train.in in file order,
then refit on all of train. Weights: int32 magic 0x3152524B, d, m, C, float32 gamma,
uint8 centers[m][d], float32 alpha[m][C]. Prediction score[c] = sum_i k(x,c_i)*alpha[i][c]."""
import json, struct, sys

import numpy as np

MAGIC = 0x3152524B
GAMMAS = [0.01, 0.02, 0.05, 0.1, 0.2]
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0]
MS = [600, 1000]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kernel(A, B, g):
    """RBF kernel between float64 row sets A (n,d) and B (m,d)."""
    a2 = (A * A).sum(axis=1)[:, None]
    b2 = (B * B).sum(axis=1)[None, :]
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-g * d2)


def fit(Kmn, Kmm, Y, lam):
    A = Kmn @ Kmn.T + lam * Kmm
    return np.linalg.solve(A, Kmn @ Y)


def pick_centers(n, m):
    idx = np.unique(np.round(np.linspace(0, n - 1, m)).astype(np.int64))
    return idx


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    nt = max(1, int(round(n * 0.2)))
    ntr, ntu = n - nt, nt
    Xtr, ytr = X[:ntr].astype(np.float64), y[:ntr]
    Xtu, ytu = X[ntr:].astype(np.float64), y[ntr:]
    Ytr = np.zeros((ntr, C)); Ytr[np.arange(ntr), ytr] = 1.0

    best = None  # (acc, -order_rank, g, lam, m)
    rank = 0
    for g in GAMMAS:
        ctr = pick_centers(ntr, max(MS))
        Kcc = kernel(ctr, ctr, g)  # placeholder shape only if empty; ctr are rows
        Cf = Xtr[ctr]
        Kcc = kernel(Cf, Cf, g)
        Kct = kernel(Cf, Xtr, g)
        KcT = kernel(Cf, Xtu, g)
        for m in MS:
            if m > len(ctr):
                continue
            Kmm = Kcc[:m, :m]
            Kmt = Kct[:m]
            Kmu = KcT[:m]
            for lam in LAMBDAS:
                al = fit(Kmt, Kmm, Ytr, lam)
                pred = np.argmax(Kmu.T @ al, axis=1)
                acc = float((pred == ytu).mean())
                key = (acc, -rank, -g, -lam, -m)
                if best is None or key > best[0]:
                    best = (key, g, lam, m)
                rank += 1
    _, g, lam, m = best[1], best[1], best[2], best[3]
    g, lam, m = best[1], best[2], best[3]

    # final fit on all of train with the chosen settings
    Xa = X.astype(np.float64)
    Ya = np.zeros((n, C)); Ya[np.arange(n), y] = 1.0
    ctr = pick_centers(n, m)
    Cf = Xa[ctr]
    Kmm = kernel(Cf, Cf, g)
    Kma = kernel(Cf, Xa, g)
    alpha = fit(Kma, Kmm, Ya, lam)

    out = struct.pack("<4if", MAGIC, d, m, C, float(g))
    out += Cf.astype(np.uint8).tobytes()
    out += alpha.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-krr-nys inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x3152524B, d, m, C; float32 gamma; uint8 centers[m][d]; float32 alpha[m][C].
 * Score[c] = sum_i exp(-g*||x-c_i||^2) * alpha[i*C+c]; output argmax class, first max wins. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(w, "KRR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, m, C; float g;
    memcpy(&d, w + 4, 4); memcpy(&m, w + 8, 4); memcpy(&C, w + 12, 4); memcpy(&g, w + 16, 4);
    if (d < 1 || m < 1 || m > 1000000 || C < 1 || C > 256 || !(g > 0.0f) ||
        nw != 20 + (long)m * d + 4L * m * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *ctr = w + 20;
    const float *alpha = (const float *)(w + 20 + (long)m * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = 0.0f;
        for (int j = 0; j < m; j++) {
            const unsigned char *cj = ctr + (long)j * d;
            int ss = 0;
            for (int t = 0; t < d; t++) { int e = (int)xi[t] - (int)cj[t]; ss += e * e; }
            float kv = expf(-g * (float)ss);
            const float *aj = alpha + (long)j * C;
            for (int c = 0; c < C; c++) sc[c] += kv * aj[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```