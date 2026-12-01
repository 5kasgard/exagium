```hypothesis
Prototype-based classifier (k-means per class) with 3 prototypes/class captures non-linear boundaries in 8x8 pixel space better than linear model. Inference computes 30 L2 distances (30*64 ops), extremely fast. Expected to exceed label-linear's 96.13% (single centroid ~93%, 3 adds non-linearity). If dev accuracy < 96%, prototypes insufficient for this representation.
```
```python
"""label-proto: prototype classifier (k-means per class) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: fixed seed, fixed iterations. Exports prototypes as uint8."""
import json, struct, sys
import numpy as np

PROTOS_PER_CLASS = 3
KMEANS_ITERS = 20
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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    protos = []
    proto_classes = []
    for c in range(C):
        Xc = X[y == c]
        n = len(Xc)
        if n == 0:
            # fallback: zero prototype
            protos.append(np.zeros(d, dtype=np.uint8))
            proto_classes.append(c)
            continue
        # k-means++ init (deterministic)
        idx = [rng.integers(n)]
        for _ in range(PROTOS_PER_CLASS - 1):
            if len(idx) >= n:
                break
            dists = np.min(np.sum((Xc[:, None] - Xc[idx]) ** 2, axis=2), axis=1)
            probs = dists / dists.sum()
            idx.append(rng.choice(n, p=probs))
        cents = Xc[idx].astype(np.float32)
        # Lloyd's algorithm
        for _ in range(KMEANS_ITERS):
            diffs = Xc[:, None, :] - cents[None, :, :]
            dists = np.sum(diffs ** 2, axis=2)
            assign = np.argmin(dists, axis=1)
            new_cents = np.zeros_like(cents)
            counts = np.zeros(PROTOS_PER_CLASS, dtype=np.int32)
            for i, a in enumerate(assign):
                new_cents[a] += Xc[i]
                counts[a] += 1
            for k in range(PROTOS_PER_CLASS):
                if counts[k] > 0:
                    cents[k] = new_cents[k] / counts[k]
        # Round to uint8
        for k in range(min(PROTOS_PER_CLASS, len(cents))):
            protos.append(np.clip(np.round(cents[k]), 0, 255).astype(np.uint8))
            proto_classes.append(c)

    P = len(protos)
    # weights.bin: magic, d, P, C, then P*d bytes prototypes, then P bytes classes
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, P, C)
    for p in protos:
        out += p.tobytes()
    out += bytes(proto_classes)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto: ./infer weights.bin in.rec N
 * Prototype classifier: nearest L2 distance to stored uint8 prototypes. */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || C != 10 || P <= 0 || P > 256 || nw != 16 + (long)P * d + P) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *protos = (const unsigned char *)(hd + 4);
    const unsigned char *pclass = protos + (long)P * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        unsigned best = 0;
        unsigned best_dist = ~0u;
        for (int p = 0; p < P; p++) {
            const unsigned char *pr = protos + (long)p * d;
            unsigned dist = 0;
            for (int j = 0; j < d; j++) {
                int diff = xi[j] - pr[j];
                dist += diff * diff;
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