```hypothesis
label-proto: Prototype-based classifier (LVQ) with 3 prototypes per class (30 total).
Exploits 2D spatial structure of 8x8 digits via non-linear Voronoi boundaries.
Should beat label-linear (0.9613) at ~3× inference cost (~15k Ir/item), still well below MLP/GBDT.
Fails if 3 prototypes/class underfit or LVQ overfits the small training set.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 3
LVQ_EPOCHS = 20
LVQ_LR0 = 0.3
LVQ_LR_DECAY = 0.95

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_init(X, k, rng):
    n = X.shape[0]
    cents = np.empty((k, X.shape[1]), np.float32)
    idx = rng.integers(n)
    cents[0] = X[idx].astype(np.float32)
    for j in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - cents[:j])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[j] = X[idx].astype(np.float32)
    for _ in range(10):
        assign = np.argmin(np.sum((X[:, None] - cents)**2, axis=2), axis=1)
        for j in range(k):
            mask = (assign == j)
            if mask.any():
                cents[j] = X[mask].mean(axis=0).astype(np.float32)
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    protos = []
    proto_class = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            cents = rng.uniform(0, 16, (K_PER_CLASS, d)).astype(np.float32)
        else:
            cents = kmeans_init(Xc, K_PER_CLASS, rng)
        protos.append(cents)
        proto_class.extend([c] * K_PER_CLASS)
    protos = np.vstack(protos)
    proto_class = np.array(proto_class, np.int64)
    P = protos.shape[0]

    lr = LVQ_LR0
    for ep in range(LVQ_EPOCHS):
        order = rng.permutation(len(X))
        for idx in order:
            x = X[idx].astype(np.float32)
            y_true = y[idx]
            dist2 = np.sum((protos - x)**2, axis=1)
            nearest = int(np.argmin(dist2))
            y_proto = proto_class[nearest]
            if y_proto == y_true:
                protos[nearest] += lr * (x - protos[nearest])
            else:
                protos[nearest] -= lr * (x - protos[nearest])
        lr *= LVQ_LR_DECAY

    magic = 0x50524F54
    out = struct.pack("<4i", magic, d, K_PER_CLASS, C)
    out += protos.astype("<f4").tobytes()
    out += proto_class.astype("<i").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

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
    if (d != 64 || K < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int P = C * K;
    long expect = 16 + (long)P * d * 4 + (long)P * 4;
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    const int32_t *proto_class = (const int32_t *)(protos + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = FLT_MAX;
        unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *pr = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = (unsigned char)proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```