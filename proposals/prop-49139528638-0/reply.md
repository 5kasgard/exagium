```hypothesis
Prototype-based classifier (label-proto): learn K=4 prototypes per class via k-means on training pixels (0..16).
Inference computes squared Euclidean distance to all 40 prototypes and picks the class of the nearest.
Why it should beat label-linear: captures non-linear class boundaries with minimal parameters; optdigits clusters are
tight and well-separated. Failure mode: if prototypes overfit noise or class distributions overlap heavily, accuracy
drops below 96%.
```

```python
"""label-proto: prototype classifier via per-class k-means.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread. Exports magic 0x50524F54, d, K, C; then K*C prototypes as uint8[d]."""
import json, struct, sys
import numpy as np

SEED = 1
K = 4  # prototypes per class
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(Xc, K, rng):
    """k-means++ init then Lloyd, returns K prototypes (uint8)."""
    n = Xc.shape[0]
    if n == 0:
        return np.zeros((K, Xc.shape[1]), dtype=np.uint8)
    if n <= K:
        protos = Xc[:K].copy()
        if n < K:
            protos[n:] = protos[0]
        return protos
    # k-means++ initialization
    idx = [rng.integers(n)]
    dist2 = np.full(n, np.inf, dtype=np.float64)
    for _ in range(1, K):
        d = ((Xc - Xc[idx[-1]]) ** 2).sum(axis=1)
        np.minimum(dist2, d, out=dist2)
        dist2[idx] = 0
        if dist2.sum() == 0:
            idx.append(rng.integers(n))
        else:
            probs = dist2 / dist2.sum()
            idx.append(rng.choice(n, p=probs))
    protos = Xc[idx].astype(np.float64)
    # Lloyd iterations
    for _ in range(MAX_ITER):
        # assign
        diffs = Xc[:, None, :] - protos[None, :, :]  # (n, K, d)
        d2 = (diffs ** 2).sum(axis=2)
        assign = d2.argmin(axis=1)
        # update
        new_protos = np.zeros_like(protos)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_protos[c] += Xc[i]
            counts[c] += 1
        for c in range(K):
            if counts[c] > 0:
                new_protos[c] /= counts[c]
            else:
                # reassign empty cluster to farthest point from largest cluster
                largest = counts.argmax()
                far_idx = d2[:, largest].argmax()
                new_protos[c] = Xc[far_idx]
        if np.allclose(protos, new_protos):
            break
        protos = new_protos
    return np.round(protos).clip(0, 255).astype(np.uint8)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    protos = np.zeros((C, K, d), dtype=np.uint8)
    for c in range(C):
        Xc = X[y == c]
        protos[c] = kmeans_class(Xc, K, rng)
    # weights: magic, d, K, C, then C*K*d bytes
    magic = 0x50524F54  # 'PROT'
    hdr = struct.pack("<4I", magic, d, K, C)
    open(sys.argv[4], "wb").write(hdr + protos.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-proto: ./infer weights.bin in.rec N
 * Prototype classifier: nearest prototype (squared Euclidean) over K per class.
 * Weights: uint32 magic=0x50524F54, d, K, C; then C*K*d bytes of prototypes (uint8). */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 256 || d < 1 || d > 1024) { fprintf(stderr, "bad params\n"); return 3; }
    size_t proto_bytes = (size_t)C * K * d;
    if (nw != 16 + proto_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *protos = (const unsigned char *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        unsigned best_class = 0;
        unsigned best_dist = ~0u;
        for (uint32_t c = 0; c < C; c++) {
            for (uint32_t p = 0; p < K; p++) {
                const unsigned char *proto = protos + ((size_t)c * K + p) * d;
                unsigned dist = 0;
                for (uint32_t j = 0; j < d; j++) {
                    int diff = (int)xi[j] - (int)proto[j];
                    dist += (unsigned)(diff * diff);
                    if (dist >= best_dist) break;  // early exit
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```