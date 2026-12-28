```hypothesis
Family: label-hcross — hashed pairwise feature-cross linear model over the card's byte encoding.
Each column contributes a one-hot main-effect table (like label-linear), plus every column pair
(j<k) contributes a hashed cross table: h(j,x_j,x_k) mod 2^16, trained by Adam on softmax CE.
Why: Adult's signal is heavily interactive (education×hours, age×occupation, marital×education);
label-linear (main effects only) caps at ~0.85-0.866 while crosses/fm reached 0.868 at 4367 Ir/item.
Inference is just 14+91 table lookups plus 91 integer hashes with C=2 floats each, so I expect
~0.865-0.870 dev accuracy at roughly 600-1000 Ir/item — matching or beating label-gbdt (0.8664,
7570 Ir/item) at ~7-10x lower cost. Failure signature: dev accuracy ≤ ~0.858 (no better than
label-linear) means the hashed crosses are not adding signal beyond main effects here.
```


```python
"""Hashed pairwise feature-cross linear model (label-hcross) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Main effects: per-column one-hot tables W1[d][256][C]. Cross effects: for every column pair (j<k),
a shared 2^16-bucket hashed table W2[M][C] with a fixed 64-bit mix, so inference is pure lookups.
Adam lr 2e-2, L2 2e-6, minibatch 128, epochs min(40, ceil(800000/n)).
Weights file: int32 magic 0x58433100, d, M, C; float32 bias[C]; float32 W1[d*256][C]; float32 W2[M][C].
"""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

SEED, BATCH, LR, L2, SAMPLES, MAX_EPOCHS = 1, 128, 2e-2, 2e-6, 800000, 40
M = 1 << 16
P1 = np.uint64(0x9E3779B97F4A7C15)
P2 = np.uint64(0xC2B2AE3D27D4EB4F)
P3 = np.uint64(0x165667B19E3779F9)
P4 = np.uint64(0xD6E8FEB86659FD93)
MAGIC = 0x58433100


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # cross indices for all column pairs, hashed once (uint64 arithmetic, same mix as infer.c)
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    pj = np.array([p[0] for p in pairs], dtype=np.uint64)
    pk = np.array([p[1] for p in pairs], dtype=np.uint64)
    a = X[:, pj.astype(np.int64)].astype(np.uint64)
    b = X[:, pk.astype(np.int64)].astype(np.uint64)
    h = pj[None, :] * P1 + a * P2 + b * P3
    h ^= h >> np.uint64(32)
    h *= P4
    h ^= h >> np.uint64(32)
    IDX2 = (h & np.uint64(M - 1)).astype(np.int64)          # (n, npairs)
    IDX1 = X + (np.arange(d) * 256)[None, :]                # (n, d)

    W1 = np.zeros((d * 256, C), np.float32)
    W2 = np.zeros((M, C), np.float32)
    bias = np.zeros(C, np.float32)
    params = [W1, W2, bias]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    npair = len(pairs)
    t = 0
    rng = np.random.default_rng(SEED)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            i1, i2 = IDX1[idx], IDX2[idx]
            z = bias + W1[i1].sum(axis=1) + W2[i2].sum(axis=1)
            z = z - z.max(axis=1, keepdims=True)
            P = np.exp(z)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(bs), y[idx]] -= 1.0
            g = (P / bs).astype(np.float32)                 # (bs, C)
            gW1 = np.zeros_like(W1)
            np.add.at(gW1, i1.ravel(),
                      np.broadcast_to(g[:, None, :], (bs, d, C)).ravel())
            gW2 = np.zeros_like(W2)
            np.add.at(gW2, i2.ravel(),
                      np.broadcast_to(g[:, None, :], (bs, npair, C)).ravel())
            gb = g.sum(axis=0)
            grads = [gW1 + L2 * W1, gW2 + L2 * W2, gb]
            t += 1
            bc1 = 1 - 0.9 ** t
            bc2 = 1 - 0.999 ** t
            for pi, (p, gr) in enumerate(zip(params, grads)):
                m[pi] *= 0.9
                m[pi] += 0.1 * gr
                v[pi] *= 0.999
                v[pi] += 0.001 * gr * gr
                p -= LR * (m[pi] / bc1) / (np.sqrt(v[pi] / bc2) + 1e-8)

    out = (struct.pack("<4i", MAGIC, d, M, C)
           + bias.astype("<f4").tobytes()
           + W1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```


```c
/* Hashed pairwise feature-cross linear model: ./infer weights.bin in.rec N
 * Record = d bytes. score[c] = bias[c] + sum_j W1[j*256+x_j][c] + sum_{j<k} W2[hash(j,x_j,x_k)][c].
 * Output: one byte per record, argmax class (first max wins). Format: see train.py. */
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

/* identical 64-bit mix to train.py */
static inline uint64_t hmix(uint64_t j, uint64_t a, uint64_t b) {
    uint64_t h = j * 0x9E3779B97F4A7C15ull + a * 0xC2B2AE3D27D4EB4Full + b * 0x165667B19E3779F9ull;
    h ^= h >> 32;
    h *= 0xD6E8FEB86659FD93ull;
    h ^= h >> 32;
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x58433100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || C < 1 || C > 256 || M < 1 || (M & (M - 1)) != 0 ||
        nw != 16L + 4L * C + 4L * ((long)d * 256 * C + (long)M * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *bias = (const float *)(hd + 4);
    const float *W1 = bias + C;
    const float *W2 = W1 + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *t = W1 + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        int p = 0;
        for (int j = 0; j < d; j++)
            for (int q = j + 1; q < d; q++, p++) {
                uint64_t hh = hmix((uint64_t)p, xi[j], xi[q]) & (uint64_t)(M - 1);
                const float *t = W2 + (long)hh * C;
                for (int c = 0; c < C; c++) acc[c] += t[c];
            }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```