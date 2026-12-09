```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ places a small set of learnable prototypes per class and updates them by pulling same-class prototypes toward inputs and pushing different-class prototypes away. For 8x8 optdigits (64 ordinal features, 10 classes, 2867 train items) a compact set of 3 prototypes/class (30 total) captures non-linear boundaries better than linear models while keeping inference extremely cheap: just 30 squared Euclidean distances per item. Fixed seed, deterministic epoch ordering, and decaying learning rate ensure reproducibility. If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear, the hypothesis fails.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only.
Exports: magic, d, P, C; float32 prototypes[P][d]; uint8 proto_class[P]."""
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
EPOCHS = 50
LR_START = 0.3
LR_END = 0.01

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d).astype(np.float32)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int32)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize prototypes: per-class mean + small noise
    P = PROTOS_PER_CLASS * C
    protos = np.zeros((P, d), dtype=np.float32)
    proto_class = np.zeros(P, dtype=np.uint8)
    for c in range(C):
        mask = (y == c)
        if not mask.any():
            continue
        mean = X[mask].mean(axis=0)
        for k in range(PROTOS_PER_CLASS):
            idx = c * PROTOS_PER_CLASS + k
            protos[idx] = mean + rng.normal(0, 0.1, size=d).astype(np.float32)
            proto_class[idx] = c

    # LVQ1 training
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            yi = y[i]
            # squared Euclidean distances
            diff = protos - x
            dist2 = (diff * diff).sum(axis=1)
            best = int(np.argmin(dist2))
            if proto_class[best] == yi:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])

    # Write weights.bin
    magic = 0x4C565131  # 'LVQ1'
    header = struct.pack("<4i", magic, d, P, C)
    body = protos.astype("<f4").tobytes() + proto_class.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class (argmin squared Euclidean distance to prototypes). */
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
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (long)P * d + (long)P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_class = (const unsigned char *)(protos + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = (float *)malloc((size_t)d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            const float *w = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xi[j] - w[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_class = proto_class[p]; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```