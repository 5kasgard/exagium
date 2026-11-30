```hypothesis
Family: label-lvq (Learning Vector Quantization prototype classifier).
Why: Optdigits 8x8 digits have clustered class-conditional densities; LVQ learns a few prototypes per class (3×10=30) capturing non-linear boundaries better than linear, with inference cost O(P·d) ≈ 1920 FLOPs/item — far cheaper than k-NN or MLP.
Failure: If dev accuracy ≤ label-linear (0.9613) or instructions/item ≥ label-mlp16 (8685), the family does not improve the Pareto frontier.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
EPOCHS = 20
LR_START = 0.1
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    
    # Encode features: z-score per byte (all ordinal for optdigits)
    mu = np.zeros(d, dtype=np.float64)
    sd = np.zeros(d, dtype=np.float64)
    Z = np.zeros((X.shape[0], d), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu[j] = v.mean()
        sd[j] = v.std() or 1.0
        Z[:, j] = ((v - mu[j]) / sd[j]).astype(np.float32)
    
    # Initialize prototypes: k-means++ per class
    protos = []
    proto_classes = []
    for c in range(C):
        class_data = Z[y == c]
        if len(class_data) == 0:
            continue
        centroids = []
        idx = rng.integers(len(class_data))
        centroids.append(class_data[idx].copy())
        for _ in range(PROTOS_PER_CLASS - 1):
            cent_arr = np.array(centroids)
            diffs = class_data[:, None] - cent_arr
            dists = np.sum(diffs * diffs, axis=2)
            min_dists = np.min(dists, axis=1)
            probs = min_dists / (min_dists.sum() + 1e-12)
            idx = rng.choice(len(class_data), p=probs)
            centroids.append(class_data[idx].copy())
        for cent in centroids:
            protos.append(cent)
            proto_classes.append(c)
    protos = np.array(protos, dtype=np.float32)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    P = len(protos)
    
    # LVQ training
    n = Z.shape[0]
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for idx in order:
            z = Z[idx]
            true_c = y[idx]
            diffs = protos - z
            dists = np.sum(diffs * diffs, axis=1)
            closest = np.argmin(dists)
            closest_c = proto_classes[closest]
            if closest_c == true_c:
                protos[closest] += lr * (z - protos[closest])
            else:
                protos[closest] -= lr * (z - protos[closest])
    
    # Save weights
    # Magic: 0x4C565131 (LVQ1)
    # d, k, P, C (k=d for all-ordinal)
    # mu[d], sd[d] (float32)
    # protos[P][d] (float32)
    # proto_classes[P] (uint8)
    k = d
    out = struct.pack("<5i", 0x4C565131, d, k, P, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += proto_classes.tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], P = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != k) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20L + (long)d * 8 + (long)P * k * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    float *mu = (float *)(wb + 20);
    float *sd = mu + d;
    float *protos = (float *)(sd + d);
    unsigned char *proto_classes = (unsigned char *)(protos + (long)P * k);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * k);
    float *dists = malloc(sizeof(float) * P);
    
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }
        for (int p = 0; p < P; p++) {
            float sum = 0.0f;
            const float *proto = protos + (long)p * k;
            for (int j = 0; j < k; j++) {
                float diff = z[j] - proto[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < P; p++) {
            if (dists[p] < dists[best_p]) best_p = p;
        }
        unsigned char best_class = proto_classes[best_p];
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```