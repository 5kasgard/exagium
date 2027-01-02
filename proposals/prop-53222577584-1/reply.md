```hypothesis
Family: label-lvq (Learning Vector Quantization with per-pixel z-score tables). 
Why: 8x8 digits have local stroke structure; LVQ learns a small set of prototypical digit templates per class (8/class=80 total) in z-scored pixel space, giving non-linear boundaries with only ~5k FLOPs/item (table lookup + 80×64 distances). Beats label-gbdt (0.9791 @ 41k Ir) by exploiting 2D prototype similarity at label-linear speed (~5k Ir). Failure sign: dev accuracy ≤ 0.975 or Ir/item > 10k.
```
```python
"""label-lvq: LVQ classifier with per-pixel z-score lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x4C565131, d, K, C; float32 encode[d][256]; float32 protos[C][K][d]."""
import json, struct, sys
import numpy as np

K = 8                 # prototypes per class
SEED, LVQ_EPOCHS, LR0 = 1, 20, 0.1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # per-pixel z-score tables (float32)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    encode = ((np.arange(256, dtype=np.float64) - mu[:, None]) / sd[:, None]).astype(np.float32)  # d x 256
    Z = encode[np.arange(d), X.T].T  # n x d, float32

    # init prototypes: k-means++ per class (deterministic)
    protos = np.zeros((C, K, d), np.float32)
    for c in range(C):
        Zc = Z[y == c]
        if len(Zc) == 0:
            protos[c] = 0
            continue
        idx = [rng.integers(len(Zc))]
        for _ in range(1, K):
            dists = np.min(np.sum((Zc[:, None] - protos[c, :len(idx)]) ** 2, axis=2), axis=1)
            probs = dists / dists.sum()
            idx.append(rng.choice(len(Zc), p=probs))
        protos[c] = Zc[idx]

    # LVQ1 refinement
    lr = LR0
    for ep in range(LVQ_EPOCHS):
        order = rng.permutation(len(Z))
        for i in order:
            z, yi = Z[i], y[i]
            dists = np.sum((protos - z) ** 2, axis=2)  # C x K
            c_min, k_min = np.unravel_index(np.argmin(dists), (C, K))
            sign = 1.0 if c_min == yi else -1.0
            protos[c_min, k_min] += sign * lr * (z - protos[c_min, k_min])
        lr *= 0.95

    # pack weights
    magic = 0x4C565131  # "LVQ1"
    hdr = struct.pack("<4i", magic, d, K, C)
    body = encode.astype("<f4").tobytes() + protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: 1 byte class 0..9.
 * Weights: magic 0x4C565131, d, K, C; float32 encode[d][256]; float32 protos[C][K][d]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K <= 0 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expect = 16L + 4L * d * 256 + 4L * C * K * d;
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *encode = (const float *)(hd + 4);
    const float *protos = encode + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *dists = malloc(C * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // encode input pixels via lookup tables
        for (int j = 0; j < d; j++) z[j] = encode[j * 256 + xi[j]];

        // squared distances to all prototypes
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                float sum = 0.0f;
                const float *p = protos + (c * K + kk) * d;
                for (int j = 0; j < d; j++) {
                    float diff = z[j] - p[j];
                    sum += diff * diff;
                }
                dists[c * K + kk] = sum;
            }
        }

        // nearest prototype wins (first min on ties)
        unsigned char best = 0;
        float best_dist = dists[0];
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                float dist = dists[c * K + kk];
                if (dist < best_dist) { best_dist = dist; best = (unsigned char)c; }
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```