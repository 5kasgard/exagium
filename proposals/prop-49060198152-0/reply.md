```hypothesis
label-lvq: Learning Vector Quantization with 3 prototypes per class (30 total). LVQ learns non-linear Voronoi boundaries capturing intra-class variation (e.g., digit writing styles) that linear models miss. Inference: 30 dot products (3x linear cost). Fails if 3 prototypes insufficient or LVQ converges poorly on this data.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
N_PROTO_PER_CLASS = 3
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    
    rng = np.random.default_rng(SEED)
    
    # Initialize prototypes: for each class, pick N_PROTO_PER_CLASS samples spaced evenly
    prototypes = []
    proto_classes = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        picks = np.linspace(0, len(idx)-1, N_PROTO_PER_CLASS, dtype=int)
        for p in picks:
            prototypes.append(X[idx[p]].copy())
            proto_classes.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)
    proto_classes = np.array(proto_classes, dtype=np.int64)
    n_proto = len(prototypes)
    
    proto_norms = np.sum(prototypes * prototypes, axis=1)
    
    # LVQ2.1 training
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            target = y[i]
            x_norm = np.dot(x, x)
            dots = prototypes @ x
            dists = x_norm + proto_norms - 2 * dots
            nearest = np.argpartition(dists, 2)[:2]
            c1, c2 = proto_classes[nearest[0]], proto_classes[nearest[1]]
            if c1 != c2 and (c1 == target or c2 == target):
                d1, d2 = dists[nearest[0]], dists[nearest[1]]
                if min(d1, d2) / (max(d1, d2) + 1e-8) > 0.5:
                    if c1 == target:
                        prototypes[nearest[0]] += lr * (x - prototypes[nearest[0]])
                        prototypes[nearest[1]] -= lr * (x - prototypes[nearest[1]])
                    else:
                        prototypes[nearest[0]] -= lr * (x - prototypes[nearest[0]])
                        prototypes[nearest[1]] += lr * (x - prototypes[nearest[1]])
                    proto_norms[nearest[0]] = np.dot(prototypes[nearest[0]], prototypes[nearest[0]])
                    proto_norms[nearest[1]] = np.dot(prototypes[nearest[1]], prototypes[nearest[1]])
    
    magic = 0x4C565131
    out = struct.pack("<4i", magic, n_proto, d, C)
    out += prototypes.astype("<f4").tobytes()
    out += proto_classes.astype("<u1").tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_proto = hd[1], d = hd[2], C = hd[3];
    if (n_proto <= 0 || d != 64 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)n_proto * d * 4 + n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *prototypes = (float *)(wb + 16);
    unsigned char *proto_class = wb + 16 + (long)n_proto * d * 4;
    
    float *proto_norms = malloc(n_proto * sizeof(float));
    for (int i = 0; i < n_proto; i++) {
        float sum = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = prototypes[(long)i * d + j];
            sum += v * v;
        }
        proto_norms[i] = sum;
    }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float x_norm = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            x_norm += v * v;
        }
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < n_proto; p++) {
            float dot = 0.0f;
            for (int j = 0; j < d; j++) {
                dot += prototypes[(long)p * d + j] * xi[j];
            }
            float score = 2.0f * dot - proto_norms[p];
            if (score > best_score) {
                best_score = score;
                best_class = proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    free(proto_norms);
    return 0;
}
```