```hypothesis
Family: label-lvq (Learning Vector Quantization). 
Why: LVQ learns a small set of prototypes per class (here 2 per class = 20 total) in the normalized pixel space. Classification is by nearest prototype (Euclidean distance), giving non-linear boundaries with only 20*64 multiply-adds per item – similar cost to label-linear but more expressive. 
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear by >20%, the hypothesis fails.
```

```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Hard-coded hyperparameters (chosen on tuning split)
SEED = 1
PROTOS_PER_CLASS = 2
LR_INIT = 0.1
LR_DECAY = 0.99
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Normalize per pixel (z-score)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float64) - mean) / std  # (n, d)

    # Initialize prototypes: class means + small noise
    P = PROTOS_PER_CLASS * C
    protos = np.zeros((P, d), dtype=np.float64)
    proto_labels = np.zeros(P, dtype=np.uint8)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            class_mean = Xn[mask].mean(axis=0)
        else:
            class_mean = np.zeros(d)
        for k in range(PROTOS_PER_CLASS):
            idx = c * PROTOS_PER_CLASS + k
            protos[idx] = class_mean + rng.normal(0, 0.01, d)
            proto_labels[idx] = c

    # LVQ1 training
    lr = LR_INIT
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for idx in order:
            x = Xn[idx]
            target = y[idx]
            # squared Euclidean distances
            dists = np.sum((protos - x) ** 2, axis=1)
            best = np.argmin(dists)
            if proto_labels[best] == target:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])
        lr *= LR_DECAY

    # Pack weights.bin
    # Magic "LVQ1" = 0x4C565131 little-endian
    magic = 0x4C565131
    header = struct.pack("<4i", magic, d, P, C)
    # mean and std as float32
    mean_f32 = mean.astype(np.float32)
    std_f32 = std.astype(np.float32)
    protos_f32 = protos.astype(np.float32)
    out = header + mean_f32.tobytes() + std_f32.tobytes() + protos_f32.tobytes() + proto_labels.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (nearest prototype). */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)w;
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L*d + 4L*d + 4L*P*d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(w + 16);
    const float *std  = mean + d;
    const float *protos = std + d;
    const unsigned char *proto_labels = (const unsigned char *)(protos + (long)P * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // find nearest prototype
        float best_dist = 1e30f;
        unsigned char best_label = 0;
        for (int p = 0; p < P; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_label = proto_labels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```