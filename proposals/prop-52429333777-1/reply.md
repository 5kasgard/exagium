```hypothesis
Family: label-rbf (radial basis function network distilled into weights, no LUT): H Gaussian units at k-means++ centers over the raw 64-d count vectors, widths by local scaling (mean distance to the 7 nearest centers), and a closed-form ridge-trained linear readout onto the 10 classes.
Why: optdigits classes are roughly unimodal blobs in pixel-count space; a Gaussian basis around k-means centers fits class boundaries much better than a linear model (label-linear 0.9613) and needs no iterative nonconvex training, so it should land near mlp16/gbdt accuracy. Inference is ~64 mults per unit + exp: with H=100 the cost should sit near label-gbdt's 42k Ir/item but with better accuracy; if H=60 it should beat mlp16's 8686 at comparable accuracy.
Failure mode: if dev accuracy stays below ~0.979 (gbdt) at any tested H, or cost exceeds gbdt's without an accuracy win, the family does not help on this task.
```
```python
"""label-rbf: RBF network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single process)
H = 100 Gaussian units at k-means++ centers (Lloyd, 25 iters, fixed seed), local widths
sigma_u = mean distance from center u to its 7 nearest training points; linear readout by
ridge regression on one-hot targets (lambda 1e-3, bias column). Weights file:
4 bytes magic "RBF1", int32 d, H, C; float32 centers[H][d], inv2s2[H], W2[H][C], b2[C].
No tuning split used: all hyperparameters fixed a priori."""
import json, struct, sys

import numpy as np

H_N, SEED, ITERS, NEIGH, LAM = 100, 1, 25, 7, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # k-means++ init
    centers = np.empty((H_N, d))
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(1)
    x_sq = (X ** 2).sum(1)
    for j in range(1, H_N):
        s = d2.sum()
        c = int(rng.integers(n)) if s <= 0 else int(rng.choice(n, p=d2 / s))
        centers[j] = X[c]
        d2 = np.minimum(d2, ((X - centers[j]) ** 2).sum(1))
    # Lloyd iterations
    c_sq = (centers ** 2).sum(1)
    for _ in range(ITERS):
        D = x_sq[:, None] - 2.0 * (X @ centers.T) + c_sq[None, :]
        lab = D.argmin(1)
        for j in range(H_N):
            m = lab == j
            if m.any():
                centers[j] = X[m].mean(0)
            else:  # empty: move to the point farthest from its center
                far = D.min(1).argmax()
                centers[j] = X[far]
        c_sq = (centers ** 2).sum(1)

    # distances to centers and local widths
    D = x_sq[:, None] - 2.0 * (X @ centers.T) + c_sq[None, :]
    D = np.maximum(D, 0.0)
    srt = np.sort(D, axis=0)[:NEIGH]
    sigma = np.maximum(srt.mean(0), 1.0)
    inv2s2 = (1.0 / (2.0 * sigma ** 2)).astype(np.float64)

    Phi = np.exp(-D * inv2s2[None, :])
    A = np.concatenate([Phi, np.ones((n, 1))], axis=1)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    M = A.shape[1]
    Wsol = np.linalg.solve(A.T @ A + LAM * np.eye(M), A.T @ Y)
    W2 = Wsol[:-1].astype(np.float32)
    b2 = Wsol[-1].astype(np.float32)

    out = b"RBF1" + struct.pack("<3i", d, H_N, C)
    out += np.ascontiguousarray(centers, dtype="<f4").tobytes()
    out += np.ascontiguousarray(inv2s2, dtype="<f4").tobytes()
    out += np.ascontiguousarray(W2, dtype="<f4").tobytes()
    out += np.ascontiguousarray(b2, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf: ./infer weights.bin in.rec N
 * Weights: magic "RBF1", int32 d, H, C; float32 centers[H][d], inv2s2[H], W2[H][C], b2[C].
 * Per record: h[u] = exp(-sum_j (x[j]-c[u][j])^2 * inv2s2[u]); score[c] = b2[c] + sum_u h[u]*W2[u][c];
 * output argmax class (first max wins), one byte per record. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, H, C;
    memcpy(&d, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d < 1 || d > 65536 || H < 1 || H > 65536 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)H * d + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *ctr = (const float *)(wb + 16), *inv2s2 = ctr + (long)H * d;
    const float *W2 = inv2s2 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * (size_t)H);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < H; u++) {
            const float *c = ctr + (long)u * d;
            float dd = 0.0f;
            for (int j = 0; j < d; j++) { float e = (float)xi[j] - c[j]; dd += e * e; }
            h[u] = expf(-dd * inv2s2[u]);
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += hu * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```