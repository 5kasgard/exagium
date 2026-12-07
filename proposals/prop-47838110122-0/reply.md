```hypothesis
Family: label-lvq (Learning Vector Quantization). Prototype-based classifier with 2 prototypes per class (20 total) in z-scored pixel space. LVQ adapts class-conditional modes (different writing styles) giving non-linear boundaries. Inference: 20 Euclidean distances (20*64 FLOPs), no matrix multiply, should be faster than label-mlp16. Fails if dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 6000.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal bytes as z-scored (per-byte mean/std from train).
Learns P=2 prototypes per class via LVQ1 with decaying learning rate.
Exports: magic 0x4C565131, d, C, P; float32 mean[d], std[d]; float32 proto[C*P][d]; uint8 proto_class[C*P]."""
import json, math, struct, sys

import numpy as np

SEED = 1
P_PER_CLASS = 2
EPOCHS = 30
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # z-score per byte (ordinal only per card)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Initialize prototypes: class means + small noise
    proto = []
    proto_cls = []
    for c in range(C):
        mask = (y == c)
        if mask.any():
            centroid = Z[mask].mean(axis=0)
        else:
            centroid = np.zeros(d, np.float32)
        for p in range(P_PER_CLASS):
            noise = rng.normal(0, 0.1, d).astype(np.float32)
            proto.append(centroid + noise)
            proto_cls.append(c)
    proto = np.array(proto, np.float32)  # [C*P, d]
    proto_cls = np.array(proto_cls, np.uint8)

    n = Z.shape[0]
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for idx in order:
            z = Z[idx]
            cls = y[idx]
            # Euclidean distances to all prototypes
            diff = proto - z
            dist2 = (diff * diff).sum(axis=1)
            best = int(np.argmin(dist2))
            best_cls = proto_cls[best]
            if best_cls == cls:
                proto[best] += lr * (z - proto[best])
            else:
                proto[best] -= lr * (z - proto[best])

    # Write weights
    magic = 0x4C565131  # 'LVQ1'
    out = struct.pack("<4i", magic, d, C, P_PER_CLASS)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += proto.astype("<f4").tobytes()
    out += proto_cls.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class (nearest prototype). */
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
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], P = (int)hd[3];
    int nproto = C * P;
    if (d <= 0 || C <= 0 || P <= 0 || nproto <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)nproto * d * 4 + (size_t)nproto;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *sd = mean + d;
    const float *proto = (const float *)(sd + d);
    const unsigned char *proto_cls = (const unsigned char *)(proto + (size_t)nproto * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zbuf = malloc((size_t)d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score
        for (int j = 0; j < d; j++) zbuf[j] = (xi[j] - mean[j]) / sd[j];
        // nearest prototype
        float best_dist = 1e30f; unsigned char best_cls = 0;
        for (int p = 0; p < nproto; p++) {
            const float *pr = proto + (size_t)p * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = zbuf[j] - pr[j];
                dist2 += diff * diff;
            }
            if (dist2 < best_dist) {
                best_dist = dist2;
                best_cls = proto_cls[p];
            }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```