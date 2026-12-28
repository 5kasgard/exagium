```hypothesis
Family: label-krrpoly2 — kernel ridge regression with the inhomogeneous polynomial kernel
k(x,xi) = (dot(x,xi)/16384 + 1)^2, solved in closed form on one-hot targets.
Why here: optdigits pixels are bounded counts (0..16), so the integer dot product is exact and the
degree-2 poly kernel captures pixel-pair interactions that linear/MLP table baselines miss; ridge in
the dual is deterministic (Cholesky/solve), needs no epochs or seeds, and n=2867 makes the Gram
matrix (65 MB) cheap. Prior data: a full kernel ridge hit 0.9916 but at 1.6M Ir/item; the poly-2
version with an integer dot should land near that accuracy (~0.99 > gbdt's 0.9791) at ~300k Ir/item,
a new point on the front. lambda is chosen on the card's tuning split (last 20% of train.in), then
retrained on all of train. Failure signature: if pairwise pixel interactions don't help, dev accuracy
stays at or below label-linear (~0.96) and the family is dead.
```

```python
"""label-krrpoly2: kernel ridge, inhomogeneous polynomial kernel of degree 2.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single process)
k(x, xi) = (dot(x, xi) / 16384 + 1)^2, dot over raw 0..16 pixel counts (exact integer arithmetic).
Weights: int32 magic 0x4B525042, n, d, C; then n*d uint8 training pixels; then float32 dual coef A[n][C].
lambda is chosen on the tuning split (last 20% of train.in, file order), then solved on all of train."""
import json, struct, sys

import numpy as np

MAGIC = 0x4B525042  # KRPB
LAMBDAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0]
SCALE = 16384.0  # max possible raw pixel dot: 16*16*64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def gram(Xa, Xb):
    # exact integer dot products on 0..16 counts, then poly-2 kernel in float64
    S = Xa.astype(np.int64) @ Xb.T.astype(np.int64)
    return (S / SCALE + 1.0) ** 2


def fit(X, y, C, lam):
    n = X.shape[0]
    K = gram(X, X)
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    A = np.linalg.solve(K + lam * np.eye(n, dtype=np.float64), Y)
    return A


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    n_tr = n - n // 5  # tuning split: last 20% in file order
    Xt, yt, Xv, yv = X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]

    best_lam, best_acc = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        A = fit(Xt, yt, C, lam)
        pred = np.argmax(gram(Xv, Xt) @ A, axis=1)
        acc = float((pred == yv).mean())
        if acc > best_acc:
            best_lam, best_acc = lam, acc

    A = fit(X, y, C, best_lam).astype(np.float32)
    out = struct.pack("<4i", MAGIC, n, X.shape[1], C)
    out += X.astype(np.uint8).tobytes()
    out += A.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-krrpoly2: ./infer weights.bin in.rec N
 * Kernel ridge, poly-2 kernel k(x,xi) = (intdot(x,xi)/16384 + 1)^2. Each input record is d bytes;
 * output is one byte, the argmax class (first max wins). Format: see train.py. */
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
    if (nw < 16 || hd[0] != 0x4B525042) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t n = hd[1], d = hd[2], C = hd[3];
    if (n < 1 || d < 1 || C < 1 || C > 256 || nw != 16 + (long)n * d + 4L * n * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *Xtr = (const unsigned char *)(hd + 4);
    const float *A = (const float *)(Xtr + (long)n * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int j = 0; j < n; j++) {
            const unsigned char *xj = Xtr + (long)j * d;
            int dot = 0;
            for (int t = 0; t < d; t++) dot += (int)xi[t] * (int)xj[t];
            float kv = ((float)dot / 16384.0f + 1.0f);
            kv = kv * kv;
            const float *aj = A + (long)j * C;
            for (int c = 0; c < C; c++) s[c] += kv * aj[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```