```hypothesis
Family: label-nystrom — multiclass kernel ridge regression with Nyström RBF landmarks. Random-features/kernel machines are strong on small dense vision tasks like optdigits (RBF-SVM is a classic ~98% top performer here), and Nyström landmarks (k-means refined, seeded) let inference run as L table lookups + exp + dot products in plain C. Expected: >= label-gbdt's 0.9791 at similar or lower Ir/item (L=256 → ~64*256 distance ops + 256 exp + 2560 fused multiply-adds). Fixed hyperparameters (L=256, ridge 0.1, median-heuristic gamma), no tuning needed. Failure mode: if dev accuracy lands below 0.979 (e.g. landmarks too few or gamma off), the hypothesis is refuted and the family should be dropped or L raised.
```
```python
"""label-nystrom: multiclass kernel ridge regression on Nyström RBF landmarks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 0, single thread)
Pipeline: scale pixels to [0,1] (/16), gamma = 1/median pairwise distance on a seeded subsample,
k-means-refine L=256 landmark centers (seeded), features phi = exp(-gamma*||x-c||^2), closed-form
ridge solve against one-hot labels with a bias column. No tuning: all hyperparameters fixed.
Weights format: int32 magic 0x4E595331, L, d, C; float32 gamma; float32 centers[L][d];
float32 W[L][C]; float32 b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x4E595331
L, LAM, SEED, KM_ITERS = 256, 0.1, 0, 25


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    xs = X.astype(np.float64) / 16.0
    rng = np.random.default_rng(SEED)

    # median heuristic for the RBF bandwidth (deterministic subsample)
    m = min(1000, n)
    sub = xs[rng.choice(n, m, replace=False)]
    sq = (sub * sub).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (sub @ sub.T)
    iu = np.triu_indices(m, 1)
    med = np.median(D2[iu])
    gamma = 1.0 / (med if med > 0 else 1.0)

    # k-means refined landmarks (seeded init, deterministic; empty clusters re-seeded)
    centers = xs[rng.choice(n, L, replace=False)].copy()
    xsq = (xs * xs).sum(1)
    for _ in range(KM_ITERS):
        D2 = xsq[:, None] + (centers * centers).sum(1)[None, :] - 2.0 * (xs @ centers.T)
        lab = D2.argmin(1)
        for c in range(L):
            mask = lab == c
            if mask.any():
                centers[c] = xs[mask].mean(0)
            else:
                centers[c] = xs[rng.integers(n)]

    # kernel ridge on Nyström features, closed form
    D2 = xsq[:, None] + (centers * centers).sum(1)[None, :] - 2.0 * (xs @ centers.T)
    Phi = np.exp(-gamma * D2)
    Phi_b = np.concatenate([Phi, np.ones((n, 1))], axis=1)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    A = Phi_b.T @ Phi_b + LAM * np.eye(L + 1)
    Wb = np.linalg.solve(A, Phi_b.T @ Y)
    W, b = Wb[:L], Wb[L]

    out = struct.pack("<3if", MAGIC, L, d, C, np.float32(gamma))
    out += centers.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-nystrom: kernel ridge over Nyström RBF landmarks. ./infer weights.bin in.rec N
 * Reads weights.bin (magic 0x4E595331, L, d, C, gamma, centers Lxd f32, W LxC f32, b C f32),
 * validates its size, and for each d-byte input record writes one output byte (argmax class,
 * first max wins). libc/libm only; C11; no reads past buffers. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0] != 0x31 || wb[1] != 0x59 || wb[2] != 0x53 || wb[3] != 0x4E) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t L, d, C;
    float gamma;
    memcpy(&L, wb + 4, 4); memcpy(&d, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&gamma, wb + 16, 4);
    if (L < 1 || L > 100000 || d < 1 || d > 65536 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long need = 20L + 4L * L * d + 4L * L * C + 4L * C;
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *centers = (const float *)(wb + 20);
    const float *W = centers + (long)L * d;
    const float *b = W + (long)L * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * L);
    float *s = malloc(sizeof(float) * C);
    if (!phi || !s) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = (uint32_t)x[pos] | (uint32_t)x[pos + 1] << 8 |
                     (uint32_t)x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *xi = x + pos + 4;
        pos += 4 + k;
        for (int l = 0; l < L; l++) {
            float dist = 0.0f;
            const float *c = centers + (long)l * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - c[j];
                dist += diff * diff;
            }
            phi[l] = expf(-gamma * dist);
        }
        for (int c2 = 0; c2 < C; c2++) s[c2] = b[c2];
        for (int l = 0; l < L; l++) {
            float p = phi[l];
            const float *wr = W + (long)l * C;
            for (int c2 = 0; c2 < C; c2++) s[c2] += p * wr[c2];
        }
        unsigned char best = 0;
        for (int c2 = 1; c2 < C; c2++) if (s[c2] > s[best]) best = (unsigned char)c2;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```