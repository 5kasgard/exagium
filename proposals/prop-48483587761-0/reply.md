```hypothesis
Family: label-proto (prototype-based nearest-centroid classifier with k-means per class).
Why: optdigits has 64 low-dimensional ordinal pixels (0..16); per-class k-means prototypes capture non-linear
class boundaries better than a linear model while keeping inference extremely cheap (just 100×64
squared distances). With P=10 prototypes/class (100 total) we expect ~0.975 accuracy at ~3000 Ir/item.
Failure: If dev accuracy ≤ 0.961 (label-linear) or Ir/item ≥ 8000, the family does not improve the frontier.
```

```python
"""label-proto: prototype classifier (per-class k-means) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy only, single thread."""
import json, struct, sys
import numpy as np

SEED = 1
P = 10          # prototypes per class
MAX_ITER = 20   # k-means iterations

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(Xc, rng):
    """Xc: (n, d) float32, return (P, d) float32 centroids."""
    n, d = Xc.shape
    if n <= P:
        # pad by repeating
        idx = np.arange(n)
        idx = np.resize(idx, P)
        return Xc[idx].copy()
    # k-means++ init (deterministic via rng)
    cents = np.empty((P, d), np.float32)
    cents[0] = Xc[rng.integers(n)]
    for i in range(1, P):
        dist2 = ((Xc[:, None, :] - cents[:i]) ** 2).sum(axis=2).min(axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = Xc[rng.choice(n, p=probs)]
    # Lloyd iterations
    for _ in range(MAX_ITER):
        dist2 = ((Xc[:, None, :] - cents) ** 2).sum(axis=2)
        assign = dist2.argmin(axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(P, np.int32)
        np.add.at(new_cents, assign, Xc)
        np.add.at(counts, assign, 1)
        mask = counts > 0
        new_cents[mask] /= counts[mask, None]
        # keep empty centroids where they are
        new_cents[~mask] = cents[~mask]
        if np.allclose(new_cents, cents):
            break
        cents = new_cents
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    all_cents = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        cents = kmeans_class(Xc, rng)
        all_cents.append(cents)
    proto = np.vstack(all_cents).astype(np.float32)   # (P*C, d)

    magic = 0x50524F54  # "PROT"
    hdr = struct.pack("<4i", magic, d, P, C)
    open(sys.argv[4], "wb").write(hdr + proto.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte class (0..9).
 * Weights: magic 0x50524F54, int32 d, P, C; then (P*C)*d float32 prototypes (class-major). */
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
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 10 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (long)P * C * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *proto = (const float *)(hd + 4);           // [P*C][d]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * P * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // compute squared L2 distance to each prototype
        for (int pc = 0; pc < P * C; pc++) {
            const float *w = proto + (long)pc * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - w[j];
                sum += diff * diff;
            }
            dist[pc] = sum;
        }
        int best_pc = 0;
        for (int pc = 1; pc < P * C; pc++)
            if (dist[pc] < dist[best_pc]) best_pc = pc;
        unsigned char cls = (unsigned char)(best_pc / P);
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```