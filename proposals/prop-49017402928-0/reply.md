```hypothesis
A Learning Vector Quantization (LVQ) classifier with 3 prototypes per class (30 total) exploits local structure in the 8×8 pixel space better than a global linear model. LVQ adapts prototype positions toward correct-class samples and away from wrong-class ones, giving piecewise-linear decision boundaries. Expected: >0.97 dev accuracy (beating label-linear's 0.961) at ~6000 Ir/item (near label-linear's 5059). Failure: <0.965 accuracy or >10000 Ir/item.
```
```python
"""LVQ family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin (deterministic: seed 1)
Exports: magic 0x4C565131, d, K, C; float32 prototypes[C*K][d] (row-major)."""
import json, struct, sys
import numpy as np

SEED = 1
K = 3                 # prototypes per class
EPOCHS = 50
LR0 = 0.1
LR_DECAY = 0.99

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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Z-score each feature (ordinal) using training statistics
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)

    # Initialize prototypes: pick K random samples per class
    proto = np.zeros((C * K, d), dtype=np.float32)
    proto_class = np.zeros(C * K, dtype=np.int64)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(K, len(idx)), replace=False)
        for k, i in enumerate(chosen):
            proto[c * K + k] = Xn[i]
            proto_class[c * K + k] = c

    # LVQ1 training
    n = Xn.shape[0]
    lr = LR0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for i in order:
            x = Xn[i]
            yi = y[i]
            # squared Euclidean distances
            diff = proto - x
            dist2 = (diff * diff).sum(axis=1)
            j = int(dist2.argmin())
            if proto_class[j] == yi:
                proto[j] += lr * diff[j]
            else:
                proto[j] -= lr * diff[j]
        lr *= LR_DECAY

    # Pack weights: magic, d, K, C, then prototypes (C*K x d) as float32 LE
    out = struct.pack("<4i", 0x4C565131, d, K, C)
    out += proto.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* LVQ inference: ./infer weights.bin in.rec N
 * Input record: d bytes (z-scored internally using training mu/sd baked into prototypes).
 * Output record: 1 byte class index (nearest prototype wins, first max wins). */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || K < 1 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long proto_count = (long)C * K;
    long expected = 16 + 4L * proto_count * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *proto = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist2 = 1e30f;
        unsigned char best_class = 0;
        for (long p = 0; p < proto_count; p++) {
            const float *w = proto + p * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xi[j] - w[j];
                dist2 += diff * diff;
            }
            if (dist2 < best_dist2) {
                best_dist2 = dist2;
                best_class = (unsigned char)(p / K);
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```