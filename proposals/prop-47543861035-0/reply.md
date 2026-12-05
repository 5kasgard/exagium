```hypothesis
Family: label-lvq (Learning Vector Quantization). Prototype-based classifier storing 3–5 codebook vectors per class; assigns each input to the class of its nearest prototype (squared Euclidean distance). Well-suited for optdigits: low-dimensional (64), ordinal pixel counts, small training set (2867), and prototype methods historically strong on this UCI dataset. Inference is a few thousand FLOPs/item—far below label-linear's cost if prototypes ≤ 30. Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5000.
```

```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic(0x4C565131), d, K, C; then K prototypes (float32[d]), K class labels (uint8)."""
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 4  # 4*10=40 prototypes total
LVQ_EPOCHS = 30
LVQ_LR_START = 0.05
LVQ_LR_END = 0.001

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize prototypes: for each class, pick PROTOS_PER_CLASS random samples (or k-means++ style)
    protos = []
    proto_labels = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        # Deterministic selection: equally spaced indices
        if len(idx) <= PROTOS_PER_CLASS:
            chosen = idx
        else:
            step = len(idx) // PROTOS_PER_CLASS
            chosen = idx[np.arange(PROTOS_PER_CLASS) * step + step // 2]
        protos.append(X[chosen])
        proto_labels.append(np.full(len(chosen), c, dtype=np.uint8))
    protos = np.vstack(protos).astype(np.float32)          # (K, d)
    proto_labels = np.concatenate(proto_labels)            # (K,)
    K = protos.shape[0]

    # LVQ1 training
    for epoch in range(LVQ_EPOCHS):
        lr = LVQ_LR_START * (LVQ_LR_END / LVQ_LR_START) ** (epoch / max(1, LVQ_EPOCHS - 1))
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            # squared Euclidean distances
            dists = np.sum((protos - x) ** 2, axis=1)
            best = int(np.argmin(dists))
            if proto_labels[best] == y[i]:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])

    # Write weights.bin
    # Header: magic, d, K, C (all int32 little-endian)
    hdr = struct.pack("<4i", 0x4C565131, d, K, C)
    # Prototypes: K * d float32 (row-major)
    proto_bytes = protos.astype("<f4").tobytes()
    # Labels: K uint8
    label_bytes = proto_labels.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(hdr + proto_bytes + label_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts 0..16). Output: 1 byte class index.
 * Weights format: magic(0x4C565131), d, K, C (int32 LE), then K*d float32 prototypes, then K uint8 labels. */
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
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (long)K * d + (long)K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *protos = (const float *)(hd + 4);
    const unsigned char *plabels = (const unsigned char *)(protos + (long)K * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *diff = (float *)malloc(sizeof(float) * d);
    if (!diff) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < K; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float delta = (float)xi[j] - proto[j];
                dist += delta * delta;
                if (dist >= best_dist) break;  // early exit
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = plabels[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    free(diff);
    return 0;
}
```