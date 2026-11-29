```hypothesis
Family: label-lvq (Learning Vector Quantization). 
Why: Optdigits pixels have spatial structure; LVQ learns a small set of prototypes per class (3×10=30) that capture local stroke patterns better than a single linear decision boundary. Inference is just 30×64 squared-distance calculations—comparable to label-linear’s 64×10 dot products. 
Failure signal: If dev accuracy ≤ 0.961 (label-linear) or Ir/item > 6000, the prototype approach does not pay off here.
```

```python
"""label-lvq: Learning Vector Quantization for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic(0x4C565131), d, P, C; prototypes[P][d] float32; proto_class[P] uint8."""
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
LR_START = 0.05
LR_END = 0.001
EPOCHS = 30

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

    # Initialize prototypes: per-class mean + small noise
    P = PROTOS_PER_CLASS * C
    protos = np.zeros((P, d), dtype=np.float32)
    proto_class = np.zeros(P, dtype=np.uint8)
    for c in range(C):
        mask = (y == c)
        if not mask.any():
            continue
        mean = X[mask].mean(axis=0).astype(np.float32)
        for k in range(PROTOS_PER_CLASS):
            idx = c * PROTOS_PER_CLASS + k
            noise = rng.normal(0, 0.5, d).astype(np.float32)
            protos[idx] = mean + noise
            proto_class[idx] = c

    # LVQ1 training
    n = X.shape[0]
    Xf = X.astype(np.float32)
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for i in order:
            x = Xf[i]
            # squared Euclidean distances
            diff = protos - x
            dists = (diff * diff).sum(axis=1)
            best = int(np.argmin(dists))
            if proto_class[best] == y[i]:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])

    # Pack weights: magic, d, P, C; prototypes[P][d] float32; proto_class[P] uint8
    magic = 0x4C565131  # "LVQ1"
    hdr = struct.pack("<4i", magic, d, P, C)
    out = hdr + protos.astype("<f4").tobytes() + proto_class.astype("<B").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class (0..C-1).
 * Weights format: int32 magic(0x4C565131), d, P, C; float32 protos[P][d]; uint8 proto_class[P]. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * (long)P * d + (long)P;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_class = (const unsigned char *)(protos + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            const float *w = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - w[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```