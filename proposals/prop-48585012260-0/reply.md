```hypothesis
Prototype-based classifier (per-class k-means) for optdigits: each digit class has multiple writing modes (prototypes) that linear models cannot capture. With 3 prototypes/class (30 total), nearest-prototype L2 distance should reach ~0.97 accuracy at ~3x linear's CPU cost (still <20k Ir/item). Failure: dev accuracy ≤ 0.9613 (linear's score) or inference cost > 20k Ir/item.
```

```python
"""label-proto: prototype classifier (per-class k-means) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic 0x50524F54, n_protos, d, then n_protos*d prototype bytes, then n_protos class bytes."""
import json, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 3
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng):
    n, d = X.shape
    # k-means++ initialization
    cents = np.empty((k, d), dtype=np.float32)
    idx = rng.integers(n)
    cents[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None, :] - cents[:i])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[i] = X[idx]
    # Lloyd's algorithm
    for _ in range(MAX_ITER):
        dist2 = np.sum((X[:, None, :] - cents)**2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, dtype=np.int32)
        for j in range(n):
            c = assign[j]
            new_cents[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_cents[c] /= counts[c]
            else:
                new_cents[c] = cents[c]
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents.astype(np.uint8)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    protos = []
    proto_classes = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        cents = kmeans(Xc.astype(np.float32), K_PER_CLASS, rng)
        protos.append(cents)
        proto_classes.extend([c] * K_PER_CLASS)
    protos = np.vstack(protos)  # (n_protos, d)
    n_protos = protos.shape[0]
    out = struct.pack("<3i", 0x50524F54, n_protos, d)
    out += protos.tobytes()
    out += np.array(proto_classes, dtype=np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Nearest prototype (squared L2) on uint8 vectors. Output: class byte per record. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_protos = (int)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int d = (int)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    if (n_protos <= 0 || d <= 0 || nw != 12L + (long)n_protos * d + n_protos) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *protos = wb + 12;
    const unsigned char *pclass = wb + 12 + (long)n_protos * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        unsigned best = 0;
        unsigned best_dist = ~0u;
        for (int p = 0; p < n_protos; p++) {
            const unsigned char *pr = protos + (long)p * d;
            unsigned dist = 0;
            for (int j = 0; j < d; j++) {
                int diff = (int)xi[j] - (int)pr[j];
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