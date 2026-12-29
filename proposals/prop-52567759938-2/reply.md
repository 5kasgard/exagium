```hypothesis
Family: label-poly2 — multinomial logistic regression on explicit degree-2 features (all 2080 pairwise products x_j*x_k plus z-scaled linear terms) for fixed-size byte label tasks. Optdigits digits are characterized by pairwise pixel co-activations; a quadratic boundary is near the sweet spot for this data (earlier poly attempts reached 0.9895, and krr hit 0.9916, so curvature clearly helps beyond the linear 0.9613 and single-hidden-layer models). Inference is one pass over the 2080 upper-triangle products dotted against 10 class rows (~23k multiply-adds), so cost should land near label-gbdt's 42k Ir/item but with higher accuracy. Training is convex softmax with Adam: deterministic, fast, no seeds beyond the shuffle. What would show it fails: dev accuracy at or below label-mlp16 (0.977) despite the extra features, meaning quadratic curvature overfits 2867 training items and regularization cannot recover it; or Ir/item several times gbdt's due to loop overhead over the 2080 pairs.
```

```python
"""label-poly2: multinomial softmax on explicit degree-2 features for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: for each pair j<=k, (x_j/16)*(x_k/16); plus linear x_j/16; plus bias. Softmax trained with Adam,
L2 1e-4, minibatch 64, epochs min(150, ceil(600000/n)). Weights folded so infer.c uses raw byte values:
weights.bin = int32 magic 0x4C325051, d, C, T (=d(d+1)/2); float32 Wq[T][C], Wl[d][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.05, 1e-4, 64, 600000, 150
MAGIC = 0x4C325051  # "QP2L"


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    Xs = X / 16.0
    feats = [Xs[:, j:j + 1] * Xs[:, j:] for j in range(d)]  # pairs (j,k), k>=j, scaled by 1/256
    F = np.concatenate(feats + [Xs, np.ones((n, 1), np.float32)], axis=1)
    W = np.zeros((F.shape[1], C), np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    rng = np.random.default_rng(SEED)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F[idx], y[idx]
            S = z @ W
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (z.T @ (P / len(yy))).astype(np.float32) + L2 * W
            t += 1
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    T = d * (d + 1) // 2
    Wq = (W[:T] / 256.0).astype(np.float32)        # raw-product coefficient: w * (x_j x_k / 256)
    Wl = (W[T:T + d] / 16.0).astype(np.float32)    # raw-linear coefficient: w * (x_j / 16)
    b = W[T + d].astype(np.float32)
    out = struct.pack("<4i", MAGIC, d, C, T) + Wq.astype("<f4").tobytes() + Wl.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2: degree-2 softmax classifier. ./infer weights.bin in.rec N
 * Reads N records of d bytes each, writes N 1-byte class records. Format (see train.py):
 * int32 magic 0x4C325051, d, C, T; float32 Wq[T][C] (pairs j<=k, row-major over pairs, class innermost),
 * Wl[d][C], b[C]. Score_c = b_c + sum_j Wl[j][c]*x_j + sum_{j<=k} Wq[t(j,k)][c]*x_j*x_k. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
    if (nw < 16 || hd[0] != 0x4C325051) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    long T = hd[3];
    if (d < 1 || C < 1 || C > 256 || T != (long)d * (d + 1) / 2 ||
        nw != 16 + 4L * (T * C + (long)d * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *Wq = (const float *)(hd + 4), *Wl = Wq + T * C, *b = Wl + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            const float *wl = Wl + (long)j * C;
            for (int c = 0; c < C; c++) acc[c] += wl[c] * xj;
        }
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            long base = (long)j * d - (long)j * (j - 1) / 2;
            for (int kk = j; kk < d; kk++) {
                float q = xj * (float)xi[kk];
                const float *row = Wq + (base + (kk - j)) * C;
                for (int c = 0; c < C; c++) acc[c] += row[c] * q;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```