```hypothesis
Prototype-based classifier (label-proto) with 3 centroids per class on z-scored pixels.
Exploits multi-modal digit shapes (e.g., different writing styles of '4') that a single linear
hyperplane cannot separate. Deterministic k-means (fixed seed, first-K init, 20 Lloyd steps)
on per-pixel z-scored features. Inference: encode on the fly, nearest centroid by squared L2.
Expected dev accuracy > 0.9613 (label-linear) at ~6000 flops/item. Fails if accuracy ≤ 0.9613.
```

```python
"""label-proto: prototype (nearest-centroid) classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread. Per-pixel z-scoring, then 3 k-means centroids per class."""
import json, struct, sys

import numpy as np

K = 3          # prototypes per class
KM_ITERS = 20  # Lloyd iterations
SEED = 1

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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # z-score per feature (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    # k-means per class
    protos = np.zeros((C * K, d), dtype=np.float32)
    for c in range(C):
        Zc = Z[y == c]
        n_c = Zc.shape[0]
        # deterministic init: first K samples (or repeat if fewer)
        if n_c >= K:
            cents = Zc[:K].copy()
        else:
            cents = np.tile(Zc[:1], (K, 1))
        for _ in range(KM_ITERS):
            # assign
            diff = Zc[:, None, :] - cents[None, :, :]  # (n_c, K, d)
            dist2 = (diff * diff).sum(axis=2)
            assign = dist2.argmin(axis=1)
            # update
            new_cents = np.zeros_like(cents)
            counts = np.zeros(K, dtype=np.int32)
            for i in range(n_c):
                a = assign[i]
                new_cents[a] += Zc[i]
                counts[a] += 1
            for k in range(K):
                if counts[k] > 0:
                    cents[k] = new_cents[k] / counts[k]
                # else keep old centroid
        protos[c*K:(c+1)*K] = cents

    # write weights: magic, d, C, K; mean[d], std[d], protos[C*K][d] (all float32 LE)
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, C, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Nearest centroid in z-scored space. 3 prototypes per class. */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 64 || C != 10 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)C * K * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = std + d;  // [C*K][d]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // encode: z = (x - mean) / std
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        // find nearest prototype
        float best_dist = 1e30f; int best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *p = proto + ((long)c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = z[j] - p[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = c;
                }
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```