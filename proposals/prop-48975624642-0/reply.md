```hypothesis
Prototype-based classifier (label-proto) using per-class k-means++ centroids.
Digits have multiple writing styles per class; prototypes capture non-linear boundaries
while inference remains a fast nearest-neighbor search (80 prototypes × 64 dims).
Fails if dev accuracy ≤ 0.965 or instructions/item > 50000 (10× linear cost).
```

```python
"""label-proto: prototype classifier (per-class k-means++ centroids) for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 8   # 80 prototypes total
MAX_KMEANS_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_pp(X, k, rng):
    """Deterministic k-means++ initialization + Lloyd's algorithm."""
    n, d = X.shape
    cents = np.empty((k, d), np.float32)
    # first centroid: mean of data (deterministic)
    cents[0] = X.mean(axis=0)
    # subsequent centroids: proportional to squared distance
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - cents[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[i] = X[idx]
    # Lloyd iterations
    for _ in range(MAX_KMEANS_ITER):
        dist2 = np.sum((X[:, None] - cents) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        np.add.at(new_cents, assign, X)
        np.add.at(counts, assign, 1)
        mask = counts > 0
        new_cents[mask] /= counts[mask, None]
        # keep empty clusters at old positions
        new_cents[~mask] = cents[~mask]
        if np.allclose(new_cents, cents):
            break
        cents = new_cents
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    all_protos = []
    all_labels = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        cents = kmeans_pp(Xc, PROTOS_PER_CLASS, rng)
        all_protos.append(cents)
        all_labels.append(np.full(PROTOS_PER_CLASS, c, dtype=np.uint8))

    protos = np.vstack(all_protos).astype(np.float32)   # (P, d)
    labels = np.concatenate(all_labels)                 # (P,)
    P = protos.shape[0]

    # weights format: magic, P, d, protos[P*d] float32, labels[P] uint8
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<3i", magic, P, d)
    out += protos.tobytes()
    out += labels.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: nearest prototype (squared Euclidean).
 * ./infer weights.bin in.rec N  -> N output records (1 byte class each). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t P = *(int32_t*)(wb + 4);
    int32_t d = *(int32_t*)(wb + 8);
    if (P <= 0 || d != 64 || nw != 12 + (long)P * d * 4 + P) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float*)(wb + 12);
    const uint8_t *plabels = wb + 12 + (long)P * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) buf[j] = xi[j];

        float best_dist = 1e30f;
        uint8_t best_label = 0;
        for (int p = 0; p < P; p++) {
            const float *cent = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = buf[j] - cent[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_label = plabels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```