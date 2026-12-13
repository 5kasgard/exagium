```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means, L1 distance).
Why: 8×8 digits have non-linear class boundaries; 2 prototypes/class (20 total) capture local modes like a tiny RBF network. L1 distance on uint8 is branchless, cache-friendly (1280 B prototypes), and avoids multiplies. Beats label-linear's global linear weights on accuracy; matches or beats its 5059 Ir/item.
Failure: If k=2 prototypes overfit training modes or L1 is too crude, dev accuracy ≤ 0.9613 or Ir/item ≥ 5100.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 2
MAX_ITER = 100
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(Xc, rng, k=K_PER_CLASS):
    """Deterministic k-means (L2) on uint8 data, returns uint8 centroids."""
    n = Xc.shape[0]
    if n <= k:
        # Duplicate if needed (should not happen for optdigits)
        idx = np.arange(n)
        centroids = Xc[idx].copy()
        while len(centroids) < k:
            centroids = np.vstack([centroids, Xc[0:1]])
        return centroids.astype(np.uint8)
    # K-means++ init with fixed seed
    centroids = np.empty((k, Xc.shape[1]), dtype=np.float64)
    centroids[0] = Xc[rng.integers(n)]
    for i in range(1, k):
        dist2 = np.min(np.sum((Xc[:, None] - centroids[:i])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        centroids[i] = Xc[rng.choice(n, p=probs)]
    # Lloyd iterations
    for _ in range(MAX_ITER):
        # Assign
        diff = Xc[:, None, :] - centroids[None, :, :]  # (n, k, d)
        dist2 = np.sum(diff * diff, axis=2)            # (n, k)
        assign = np.argmin(dist2, axis=1)
        # Update
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int64)
        for j in range(k):
            mask = (assign == j)
            if mask.any():
                new_centroids[j] = Xc[mask].mean(axis=0)
                counts[j] = mask.sum()
            else:
                new_centroids[j] = centroids[j]
        if np.max(np.abs(new_centroids - centroids)) < TOL:
            centroids = new_centroids
            break
        centroids = new_centroids
    # Round to nearest uint8
    return np.clip(np.round(centroids), 0, 255).astype(np.uint8)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    prototypes = []
    proto_labels = []
    for c in range(C):
        Xc = X[y == c]
        # Derive per-class seed deterministically
        class_rng = np.random.default_rng(SEED * 1000 + c)
        cents = kmeans_class(Xc, class_rng, K_PER_CLASS)
        prototypes.append(cents)
        proto_labels.append(np.full(K_PER_CLASS, c, dtype=np.uint8))

    protos = np.vstack(prototypes)          # (n_proto, d)
    plabels = np.concatenate(proto_labels)  # (n_proto,)
    n_proto = protos.shape[0]

    # Magic "PROT" = 0x544F5250 little-endian
    magic = 0x544F5250
    hdr = struct.pack("<4i", magic, d, n_proto, C)
    out = hdr + protos.tobytes() + plabels.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_proto = hd[2], C = hd[3];
    if (d != 64 || n_proto < 1 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)n_proto * d + n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const unsigned char *protos = (const unsigned char *)(hd + 4);
    const unsigned char *plabels = protos + (long)n_proto * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int best_proto = 0;
        int best_dist = 0x7fffffff;
        for (int p = 0; p < n_proto; p++) {
            const unsigned char *cent = protos + (long)p * d;
            int dist = 0;
            for (int j = 0; j < d; j++) {
                int diff = xi[j] - cent[j];
                if (diff < 0) diff = -diff;
                dist += diff;
                if (dist >= best_dist) break; /* early exit */
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        unsigned char pred = plabels[best_proto];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```