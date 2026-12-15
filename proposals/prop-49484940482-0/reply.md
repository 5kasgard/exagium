```hypothesis
Family: label-lvq (Learning Vector Quantization). Optdigits has well-separated clusters per digit; LVQ learns a small set of prototypes per class that adapt to class boundaries. With 3 prototypes/class (30 total), inference is a few thousand FLOPs – faster than label-mlp16. If prototypes fail to capture intra-class variation or overfit the small training set, accuracy will fall below label-linear (0.9613).
```

```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Normalizes each ordinal feature (z-score).
Trains 3 prototypes per class with LVQ1, 50 epochs, decaying learning rate.
Exports: magic 0x4C565131, d, P, C; float32 mean[d], std[d]; float32 proto[P][d]; uint8 proto_label[P]."""
import json, math, struct, sys

import numpy as np

PROTOS_PER_CLASS = 3
SEED = 1
EPOCHS = 50
LR_START = 0.1
LR_END = 0.001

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

    # Normalize per feature (ordinal z-score)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # Initialize prototypes: for each class, pick PROTOS_PER_CLASS random samples from that class
    prototypes = []
    proto_labels = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(PROTOS_PER_CLASS, len(idx)), replace=False)
        for i in chosen:
            prototypes.append(Xn[i].copy())
            proto_labels.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)  # (P, d)
    proto_labels = np.array(proto_labels, dtype=np.uint8)
    P = prototypes.shape[0]

    # LVQ1 training
    n = Xn.shape[0]
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / (EPOCHS - 1)) if EPOCHS > 1 else LR_START
        order = rng.permutation(n)
        for i in order:
            x = Xn[i].astype(np.float32)
            # find nearest prototype (Euclidean distance)
            diffs = prototypes - x  # (P, d)
            dists = np.sum(diffs * diffs, axis=1)
            best = np.argmin(dists)
            if proto_labels[best] == y[i]:
                prototypes[best] += lr * (x - prototypes[best])
            else:
                prototypes[best] -= lr * (x - prototypes[best])

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    # header: magic, d, P, C
    hdr = struct.pack("<4i", magic, d, P, C)
    # mean and std as float32
    mean_bytes = mean.astype(np.float32).tobytes()
    std_bytes = std.astype(np.float32).tobytes()
    # prototypes (P * d float32)
    proto_bytes = prototypes.astype(np.float32).tobytes()
    # prototype labels (P bytes)
    label_bytes = proto_labels.tobytes()
    open(sys.argv[4], "wb").write(hdr + mean_bytes + std_bytes + proto_bytes + label_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output: one byte class label.
 * Weights format: magic 0x4C565131, int32 d, P, C; float32 mean[d], std[d]; float32 proto[P][d]; uint8 proto_label[P]. */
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
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * (long)P * d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = (const float *)(std + d);
    const unsigned char *proto_label = (const unsigned char *)(proto + (long)P * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // find nearest prototype (squared Euclidean)
        float best_dist = 1e30f;
        unsigned char best_label = 0;
        for (int p = 0; p < P; p++) {
            const float *w = proto + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - w[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_label = proto_label[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```