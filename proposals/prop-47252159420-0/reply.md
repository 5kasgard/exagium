```hypothesis
Family: label-lvq (Learning Vector Quantization). Optdigits has spatially structured 8x8 pixels where linear models ignore locality; LVQ learns a small set of prototypes per class (10/class = 100 total) capturing non-linear boundaries. Inference is a single pass over prototypes (100 × 64 multiply-adds), targeting ~10k Ir/item. Success: dev accuracy ≥ 0.965 at ≤ 15k Ir/item. Failure: accuracy < 0.962 or cost > 20k Ir/item.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Learns 10 prototypes per class via LVQ2.1.
Weights format: magic 0x4C565131, d, C, P (prototypes per class); float32 protos[P*C][d]; uint8 labels[P*C]."""
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 10
EPOCHS = 30
LR_START = 0.05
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
    P = PROTOS_PER_CLASS
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Initialize prototypes: for each class, pick P random samples from that class
    protos = np.zeros((P * C, d), dtype=np.float32)
    proto_labels = np.zeros(P * C, dtype=np.uint8)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(P, len(idx)), replace=False)
        protos[c*P:(c+1)*P] = X[chosen].astype(np.float32)
        proto_labels[c*P:(c+1)*P] = c

    Xf = X.astype(np.float32)
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        order = rng.permutation(n)
        for i in order:
            x = Xf[i]
            yi = y[i]
            # squared Euclidean distances
            diff = protos - x
            dist2 = np.sum(diff * diff, axis=1)
            # find two closest prototypes
            best_two = np.argpartition(dist2, 2)[:2]
            p1, p2 = best_two[0], best_two[1]
            l1, l2 = proto_labels[p1], proto_labels[p2]
            # LVQ2.1 update: only if one correct, one incorrect, and x near boundary
            if (l1 == yi) != (l2 == yi):  # exactly one correct
                d1, d2 = dist2[p1], dist2[p2]
                # window rule: min(d1,d2)/max(d1,d2) > (1-w)/(1+w) with w=0.3
                if min(d1, d2) / (max(d1, d2) + 1e-8) > (1 - 0.3) / (1 + 0.3):
                    if l1 == yi:
                        protos[p1] += lr * (x - protos[p1])
                        protos[p2] -= lr * (x - protos[p2])
                    else:
                        protos[p1] -= lr * (x - protos[p1])
                        protos[p2] += lr * (x - protos[p2])

    # Write weights
    magic = 0x4C565131  # 'LVQ1'
    total_protos = P * C
    out = struct.pack("<4i", magic, d, C, P)
    out += protos.astype("<f4").tobytes()
    out += proto_labels.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (nearest prototype).
 * Weights: magic, d, C, P; float32 protos[P*C][d]; uint8 labels[P*C]. */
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
    int d = hd[1], C = hd[2], P = hd[3];
    int total_protos = P * C;
    long expected = 16L + 4L * (long)total_protos * d + total_protos;
    if (nw != expected || d <= 0 || C <= 0 || P <= 0 || C > 256) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_labels = (const unsigned char *)protos + 4L * total_protos * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *diff = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_dist = 1e30f;
        unsigned char best_label = 0;
        for (int p = 0; p < total_protos; p++) {
            const float *proto = protos + (long)p * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float delta = xi[j] - proto[j];
                dist2 += delta * delta;
            }
            if (dist2 < best_dist) {
                best_dist = dist2;
                best_label = proto_labels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    free(diff);
    return 0;
}
```