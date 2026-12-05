```hypothesis
Family: label-proto (per-class k-means prototypes). Optdigits digits have distinct visual modes per class; a few
prototypes (k=3) capture stroke variations better than a single linear boundary. Inference is a fast L1 scan over
30×64 uint8 centroids. Expect >96.5% dev accuracy (beating label-linear's 96.1%) at ~1500 Ir/item (well below
label-linear's 5058). If dev accuracy ≤95.5% or Ir/item >3000, the approach fails.
```

```python
"""label-proto: per-class k-means prototypes for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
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
    """X: (n, d) float32, return (k, d) float32 centroids."""
    n, d = X.shape
    if n <= k:
        # Pad with zeros if fewer samples than k (should not happen for optdigits)
        cents = np.zeros((k, d), dtype=np.float32)
        cents[:n] = X
        return cents
    # k-means++ initialization
    cents = np.empty((k, d), dtype=np.float32)
    idx = rng.integers(n)
    cents[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None, :] - cents[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[i] = X[idx]
    # Lloyd iterations
    for _ in range(MAX_ITER):
        diff = X[:, None, :] - cents[None, :, :]          # (n, k, d)
        dist2 = np.sum(diff * diff, axis=2)               # (n, k)
        assign = np.argmin(dist2, axis=1)                 # (n,)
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
                # Re-initialize empty cluster to a random point
                new_cents[c] = X[rng.integers(n)]
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    all_cents = []
    all_labels = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        # Deterministic per-class seed
        class_rng = np.random.default_rng(SEED + c + 12345)
        cents = kmeans(Xc, K_PER_CLASS, class_rng)
        all_cents.append(cents)
        all_labels.extend([c] * K_PER_CLASS)

    cents = np.vstack(all_cents)           # (n_protos, d) float32
    proto_labels = np.array(all_labels, dtype=np.uint8)
    n_protos = cents.shape[0]

    # Round centroids to uint8 for fast integer L1 distance
    cents_u8 = np.rint(cents).clip(0, 255).astype(np.uint8)

    # Weights format: magic, d, n_protos, C, K_PER_CLASS, cents_u8[n_protos*d], proto_labels[n_protos]
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<5i", magic, d, n_protos, C, K_PER_CLASS)
    out += cents_u8.tobytes()
    out += proto_labels.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output: one byte class (argmin L1 distance to prototypes). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_protos = hd[2], C = hd[3], k_per_class = hd[4];
    if (d != 64 || C != 10 || k_per_class != 3 || n_protos != 30) {
        fprintf(stderr, "unexpected header values\n"); return 3;
    }
    long expected = 20L + (long)n_protos * d + n_protos;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *cents = (const unsigned char *)(hd + 5);
    const unsigned char *proto_labels = cents + (long)n_protos * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int best_proto = -1;
        int best_dist = 0x7fffffff;
        for (int p = 0; p < n_protos; p++) {
            const unsigned char *cp = cents + (long)p * d;
            int dist = 0;
            for (int j = 0; j < d; j++) {
                int diff = xi[j] - cp[j];
                if (diff < 0) diff = -diff;
                dist += diff;
                if (dist >= best_dist) break; /* early exit */
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        unsigned char best_class = proto_labels[best_proto];
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```