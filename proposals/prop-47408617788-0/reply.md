```hypothesis
Family: label-proto (Learning Vector Quantization with 3 prototypes per class).
Why: Optdigits forms tight per-digit clusters in pixel space; LVQ learns a small set of prototypes that capture non-linear boundaries with only 30×64 distance computations per item, far cheaper than k-NN (2867×64) and more expressive than linear.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 8000 (label-mlp16 cost).
```
```python
"""label-proto: LVQ prototype classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x50524F54, d, M, C; float32 prototypes[C*M][d]."""
import json, struct, sys
import numpy as np

SEED = 1
M_PER_CLASS = 3          # prototypes per class
EPOCHS = 30
ALPHA0 = 0.1
ALPHA_END = 0.001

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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Normalize to [0,1] for stable distances
    Xf = X.astype(np.float32) / 16.0

    # Initialize prototypes: pick M_PER_CLASS random samples per class
    protos = []
    proto_labels = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(M_PER_CLASS, len(idx)), replace=False)
        protos.append(Xf[chosen])
        proto_labels.append(np.full(len(chosen), c, dtype=np.int64))
    protos = np.vstack(protos)          # (P, d)
    proto_labels = np.concatenate(proto_labels)  # (P,)
    P = protos.shape[0]

    # LVQ1 training
    for ep in range(EPOCHS):
        alpha = ALPHA0 * (ALPHA_END / ALPHA0) ** (ep / (EPOCHS - 1)) if EPOCHS > 1 else ALPHA0
        order = rng.permutation(n)
        for i in order:
            x = Xf[i]
            # squared Euclidean distances to all prototypes
            dists = np.sum((protos - x) ** 2, axis=1)
            best = np.argmin(dists)
            if proto_labels[best] == y[i]:
                protos[best] += alpha * (x - protos[best])
            else:
                protos[best] -= alpha * (x - protos[best])

    # Write weights.bin
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, M_PER_CLASS, C)
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input: d-byte records (uint8 pixels 0..16). Output: 1-byte class index.
 * Weights: magic 0x50524F54, int32 d, M, C; float32 protos[C*M][d]. */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    int P = C * M;
    if (d <= 0 || M <= 0 || C <= 0 || C > 256 || nw != 16 + 4L * (long)P * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xbuf = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xbuf[j] = xi[j] / 16.0f;
        float best_dist = 1e30f; int best_class = 0;
        for (int p = 0; p < P; p++) {
            const float *w = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xbuf[j] - w[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = p / M;   // class index
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```