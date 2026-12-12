```hypothesis
Prototype classifier (label-proto): per-class k-means centroids (k=4, 40 prototypes total).
Why: optdigits classes are multi-modal in pixel space; 4 centroids/class capture non-linear boundaries
better than linear logistic regression. Inference is just 40x64 squared Euclidean distances
(~2.5k ops), far cheaper than MLP16 (8.7k Ir/item). If dev accuracy <= 0.9613, the family fails.
```
```python
"""label-proto: prototype classifier with per-class k-means centroids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 4
MAX_ITER = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(Xc, k, rng):
    """k-means++ init then Lloyd's algorithm. Xc: (n, d) float32."""
    n, d = Xc.shape
    if n <= k:
        cents = Xc[:k].copy()
        if n < k:
            cents = np.vstack([cents, rng.uniform(0, 16, (k - n, d)).astype(np.float32)])
        return cents
    cents = np.empty((k, d), np.float32)
    cents[0] = Xc[rng.integers(n)]
    for i in range(1, k):
        dist2 = np.min(np.sum((Xc[:, None] - cents[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = Xc[rng.choice(n, p=probs)]
    for _ in range(MAX_ITER):
        dist2 = np.sum((Xc[:, None] - cents) ** 2, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        for j in range(k):
            mask = labels == j
            if mask.any():
                new_cents[j] = Xc[mask].mean(axis=0)
                counts[j] = mask.sum()
            else:
                new_cents[j] = cents[j]
        if np.allclose(cents, new_cents):
            break
        cents = new_cents
    return cents.astype(np.uint8)  # quantize to 0..16

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    prototypes = []
    proto_class = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        cents = kmeans_class(Xc, K_PER_CLASS, rng)
        prototypes.append(cents)
        proto_class.extend([c] * K_PER_CLASS)
    prototypes = np.vstack(prototypes)  # (K*C, d)
    proto_class = np.array(proto_class, dtype=np.uint8)
    K_total = prototypes.shape[0]

    # weights.bin: magic, d, K_total, C, prototypes (K_total*d uint8), proto_class (K_total uint8)
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4I", magic, d, K_total, C)
    out += prototypes.tobytes()
    out += proto_class.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto: nearest prototype classifier. ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class (0..9). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64 || K % C != 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    size_t exp = 16 + (size_t)K * d + K;
    if (nw != exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }
    const unsigned char *protos = (const unsigned char *)(hd + 4);
    const unsigned char *pclass = protos + (size_t)K * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        unsigned best = 0;
        unsigned best_dist = ~0u;
        for (uint32_t p = 0; p < K; p++) {
            unsigned dist = 0;
            const unsigned char *cent = protos + (size_t)p * d;
            for (uint32_t j = 0; j < d; j++) {
                int diff = (int)xi[j] - (int)cent[j];
                dist += (unsigned)(diff * diff);
            }
            if (dist < best_dist) {
                best_dist = dist;
                best = pclass[p];
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```