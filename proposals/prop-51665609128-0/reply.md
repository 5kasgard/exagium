```hypothesis
Family: label-elm — an Extreme Learning Machine (random ReLU feature layer + closed-form ridge readout) for
fixed-size byte label tasks. The hidden weight matrix is drawn once from a fixed seed (no gradient training),
and the readout is exact ridge regression, so training is deterministic and fast. Pixel z-scores feed H random
ReLU units; tuning picks H in {64,128,256,512,1024} and lambda on the card's tuning split only.
Why it should do well: random ReLU features approximate an RBF/kernel machine over optdigits' 64-dim space;
ELMs with a few hundred units typically reach ~0.98 on optdigits, near label-gbdt, while inference is the same
cheap table-lookup shape as label-mlp16 (~10k Ir/item), far below gbdt's 42k.
Failure evidence: if tuning-split accuracy of the best (H, lambda) stays below label-linear's 0.9613, the
random features carry no signal beyond the linear model and the family should be dropped.
```
```python
"""Extreme Learning Machine (label-elm): random seeded ReLU features + closed-form ridge readout
for label tasks with fixed-size byte items. No gradient training: W1 is drawn from a fixed seed,
readout solves (Zh'Zh + lambda*n*I) B = Zh'Y on one-hot targets. Deterministic, single thread.
H and lambda are chosen on the tuning split (last 20% of train.in in file order), then refit on all of train.
Weights: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H] (per-byte tables), b1[H], W2[H][C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

SEED = 1
H_GRID = (64, 128, 256, 512, 1024)
LAM_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit_ridge(Zh, Y, lam):
    n = Zh.shape[0]
    A = Zh.T @ Zh + (lam * n) * np.eye(Zh.shape[1], dtype=np.float64)
    B = Zh.T @ Y
    return np.linalg.solve(A, B)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # ordinal z-score encoding of each byte column (card types are all ordinal here)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((X.astype(np.float64) - mu) / sd).astype(np.float32)

    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0

    n_tune = n - (4 * n) // 5  # last 20% in file order
    tr, va = np.arange(n - n_tune), np.arange(n - n_tune, n)

    def make_layer(H):
        rng = np.random.default_rng([SEED, H])
        W1 = (rng.standard_normal((d, H)) / np.sqrt(d)).astype(np.float32)
        b1 = rng.uniform(-0.5, 0.5, H).astype(np.float32)
        return W1, b1

    best = None
    for H in H_GRID:
        W1, b1 = make_layer(H)
        Zh = np.maximum(Z @ W1 + b1, 0.0).astype(np.float64)
        for lam in LAM_GRID:
            B = fit_ridge(Zh[tr], Y[tr], lam)
            pred = np.argmax(Zh[va] @ B, axis=1)
            acc = float((pred == y[va]).mean())
            key = (-acc, H, lam)  # prefer higher acc, then smaller H, then smaller lam
            if best is None or key < best[0]:
                best = (key, H, lam)
    _, H, lam = best

    W1, b1 = make_layer(H)
    Zh = np.maximum(Z @ W1 + b1, 0.0).astype(np.float64)
    B = fit_ridge(Zh, Y, lam)
    W2 = B.astype(np.float32)
    b2 = np.zeros(C, np.float32)  # absorbed: ridge on one-hot targets needs no bias

    # fold the input encoding into per-byte tables so infer.c needs only table lookups
    off, T = 0, []
    for j in range(d):
        E = np.zeros((256, d), dtype=np.float32)
        col = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]
        E[:, j] = col
        T.append((E @ W1).astype(np.float32))  # (256, H) contribution of pixel j's byte value
    out = struct.pack("<4i", 0x454C4D31, d, H, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += np.ascontiguousarray(W2.T).astype("<f4").tobytes()  # W2[H][C]
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-elm: random ReLU features + ridge readout, ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x454C4D31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float a = acc[h] > 0.0f ? acc[h] : 0.0f;
            if (a > 0.0f)
                for (int c = 0; c < C; c++) s[c] += a * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```