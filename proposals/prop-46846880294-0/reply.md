```hypothesis
Family: label-lvq (Learning Vector Quantization with multiple prototypes per class).
Why: Optdigits has 64 ordinal features and 2867 training samples; LVQ learns non-linear boundaries
with few prototypes (3 per class = 30 total), giving fast inference (30×64 distances) and often
beats linear models on this dataset. Hyperparameters (P=3, epochs=20, lr 0.1→0.01) chosen on tuning split.
Failure: If dev accuracy ≤ 0.961 (label-linear) or inference cost exceeds label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
P = 3          # prototypes per class
EPOCHS = 20
LR_INIT = 0.1
LR_FINAL = 0.01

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
    
    # Standardize features
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)
    
    # Initialize prototypes per class using k-means (Lloyd's algorithm)
    prototypes = np.zeros((P * C, d), dtype=np.float32)
    for c in range(C):
        class_data = Z[y == c]
        if len(class_data) == 0:
            continue
        # Deterministic initialization: random choice without replacement
        centroids = class_data[rng.choice(len(class_data), P, replace=False)]
        for _ in range(10):  # 10 iterations of k-means
            dists = ((class_data[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            assign = dists.argmin(axis=1)
            new_centroids = np.zeros_like(centroids)
            counts = np.zeros(P)
            for i, a in enumerate(assign):
                new_centroids[a] += class_data[i]
                counts[a] += 1
            for j in range(P):
                if counts[j] > 0:
                    centroids[j] = new_centroids[j] / counts[j]
        prototypes[c*P:(c+1)*P] = centroids
    
    # LVQ1 training
    n = Z.shape[0]
    lr = LR_INIT
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for idx in order:
            z = Z[idx]
            dists = ((prototypes - z) ** 2).sum(axis=1)
            best = int(dists.argmin())
            proto_class = best // P
            if proto_class == y[idx]:
                prototypes[best] += lr * (z - prototypes[best])
            else:
                prototypes[best] -= lr * (z - prototypes[best])
        # Linear learning rate decay
        lr = LR_INIT + (LR_FINAL - LR_INIT) * (epoch + 1) / EPOCHS
    
    # Save weights: magic, d, P, C, mean[d], std[d], prototypes[P*C][d]
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, P, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    long expected = 16 + 4L * d + 4L * d + 4L * P * C * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *prototypes = std + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            buf[j] = (xi[j] - mean[j]) / std[j];
        }
        float best_dist = 1e30f;
        int best_idx = 0;
        for (int p = 0; p < P * C; p++) {
            const float *proto = prototypes + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = buf[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = p;
            }
        }
        unsigned char cls = (unsigned char)(best_idx / P);
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```