```hypothesis
Family: label-proto (prototype-based classifier with learned class prototypes).
Why: Optdigits has strong spatial structure in 8x8 pixel grids. A small set of learned prototypes per class captures intra-class variation (writing styles) better than a single linear separator, while being far faster than k-NN (which stores all 2867 training items) and more interpretable than MLPs. With 5 prototypes/class (50 total), inference is ~3200 FLOPs/item.
Failure signal: If dev accuracy ≤ 0.961 (label-linear) or Ir/item > 10000, the family does not justify its complexity.
```

```python
"""label-proto: prototype-based classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Learns K prototypes per class on z-scored ordinal features via k-means++ init + LVQ refinement.
Exports: magic(0x50524F54), d, K, C; float32 mean[d], std[d]; float32 proto[C*K][d]."""
import json, math, struct, sys

import numpy as np

K = 5
SEED, LVQ_EPOCHS, LVQ_LR, LVQ_DECAY = 1, 20, 0.05, 0.95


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # z-score encoding (ordinal only per card)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # k-means++ init per class
    proto = np.zeros((C * K, d), np.float32)
    for c in range(C):
        Zc = Z[y == c]
        if len(Zc) == 0:
            proto[c * K:(c + 1) * K] = rng.normal(0, 1, (K, d)).astype(np.float32)
            continue
        # first centroid random
        idx = rng.integers(len(Zc))
        cents = [Zc[idx]]
        for _ in range(1, K):
            dist2 = np.min(np.sum((Zc[:, None] - np.array(cents)) ** 2, axis=2), axis=1)
            probs = dist2 / dist2.sum()
            idx = rng.choice(len(Zc), p=probs)
            cents.append(Zc[idx])
        proto[c * K:(c + 1) * K] = np.array(cents, np.float32)

    # LVQ refinement
    lr = LVQ_LR
    for _ in range(LVQ_EPOCHS):
        order = rng.permutation(len(Z))
        for i in order:
            z, yi = Z[i], y[i]
            dist2 = np.sum((proto - z) ** 2, axis=1)
            best = int(np.argmin(dist2))
            best_c = best // K
            if best_c == yi:
                proto[best] += lr * (z - proto[best])
            else:
                proto[best] -= lr * (z - proto[best])
                # pull correct class's nearest prototype closer
                c_start, c_end = yi * K, (yi + 1) * K
                c_best = c_start + int(np.argmin(dist2[c_start:c_end]))
                proto[c_best] += lr * (z - proto[c_best])
        lr *= LVQ_DECAY

    # pack weights
    out = struct.pack("<4i", 0x50524F54, d, K, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += proto.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (nearest prototype).
 * Weights: magic, d, K, C; float32 mean[d], std[d]; float32 proto[C*K][d]. */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expect = 16L + 8L * d + 4L * (long)C * K * d;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = std + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        float best_dist = 1e30f; int best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
                const float *pr = proto + ((long)c * K + p) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = z[j] - pr[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) { best_dist = dist; best_class = c; }
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```