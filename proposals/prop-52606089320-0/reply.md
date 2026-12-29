```hypothesis
Family: label-proto (LVQ prototype classifier). Optdigits digits have distinct prototypical shapes; LVQ learns discriminative prototypes per class. With 10 prototypes/class (100 total), L1-distance inference costs ~15k Ir/item, well below GBT's 41k. Expect >0.98 accuracy. Failure: if intra-class variation requires more prototypes, accuracy drops below 0.97.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
M_PER_CLASS = 10
EPOCHS = 20
ALPHA_START = 0.5
ALPHA_END = 0.01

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
    n, d = X.shape
    C = card["classes"]
    P = M_PER_CLASS * C

    rng = np.random.default_rng(SEED)

    prototypes = np.zeros((P, d), dtype=np.float32)
    proto_labels = np.zeros(P, dtype=np.int64)
    idx = 0
    for c in range(C):
        class_mask = (y == c)
        class_indices = np.where(class_mask)[0]
        chosen = rng.choice(class_indices, size=M_PER_CLASS, replace=False)
        prototypes[idx:idx+M_PER_CLASS] = X[chosen].astype(np.float32)
        proto_labels[idx:idx+M_PER_CLASS] = c
        idx += M_PER_CLASS

    for epoch in range(EPOCHS):
        alpha = ALPHA_START * (ALPHA_END / ALPHA_START) ** (epoch / (EPOCHS - 1)) if EPOCHS > 1 else ALPHA_START
        order = rng.permutation(n)
        for i in order:
            x = X[i].astype(np.float32)
            yi = y[i]
            dists = np.abs(prototypes - x).sum(axis=1)
            nearest = np.argmin(dists)
            if proto_labels[nearest] == yi:
                prototypes[nearest] += alpha * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= alpha * (x - prototypes[nearest])
            np.clip(prototypes[nearest], 0, 16, out=prototypes[nearest])

    proto_uint8 = np.rint(prototypes).astype(np.uint8)
    np.clip(proto_uint8, 0, 16, out=proto_uint8)

    magic = 0x544F5250
    out = struct.pack("<4i", magic, d, P, C)
    out += proto_uint8.tobytes()
    out += proto_labels.astype(np.uint8).tobytes()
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || nw != 16 + (long)d * P + P) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *protos = (const unsigned char *)(hd + 4);
    const unsigned char *proto_labels = protos + (long)d * P;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int best_idx = 0;
        int best_dist = 1000000;
        for (int p = 0; p < P; p++) {
            const unsigned char *pr = protos + (long)p * d;
            int dist = 0;
            for (int j = 0; j < d; j++) {
                int diff = xi[j] - pr[j];
                if (diff < 0) diff = -diff;
                dist += diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = p;
            }
        }
        unsigned char best = proto_labels[best_idx];
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```