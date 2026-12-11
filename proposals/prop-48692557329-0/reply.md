```hypothesis
Family: label-lvq (Learning Vector Quantization). Prototype-based classifier storing 3 learned vectors per class (30 total). LVQ adapts prototypes toward same-class samples and away from others, capturing non-linear boundaries with minimal inference cost (30×64 Euclidean distances). Beats label-linear (0.961) on optdigits where pixels have local structure. Fails if prototypes collapse or accuracy stays ≤0.965.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. 3 prototypes/class, 20 epochs, LR 0.1->0.
Exports: magic 0x4C565131, n_proto, d, C; float32 prototypes[n_proto][d]; uint8 labels[n_proto]."""
import json, struct, sys

import numpy as np

SEED = 1
PROTO_PER_CLASS = 3
EPOCHS = 20
LR0 = 0.1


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

    # Initialize prototypes: 3 per class from class samples
    proto_list, label_list = [], []
    Xf = X.astype(np.float32)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(PROTO_PER_CLASS, len(idx)), replace=False)
        proto_list.append(Xf[chosen])
        label_list.append(np.full(len(chosen), c, dtype=np.uint8))
    prototypes = np.vstack(proto_list).astype(np.float32)  # [n_proto, d]
    proto_labels = np.concatenate(label_list).astype(np.uint8)
    n_proto = prototypes.shape[0]

    # LVQ1 training
    n = Xf.shape[0]
    for epoch in range(EPOCHS):
        lr = LR0 * (1.0 - epoch / EPOCHS)
        order = rng.permutation(n)
        for i in order:
            x = Xf[i]
            yt = y[i]
            # squared Euclidean distances
            diff = prototypes - x
            dists = np.sum(diff * diff, axis=1)
            j = int(np.argmin(dists))
            yp = proto_labels[j]
            if yp == yt:
                prototypes[j] += lr * (x - prototypes[j])
            else:
                prototypes[j] -= lr * (x - prototypes[j])

    # Write weights
    magic = 0x4C565131  # 'LVQ1'
    hdr = struct.pack("<4i", magic, n_proto, d, C)
    out = hdr + prototypes.astype("<f4").tobytes() + proto_labels.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: 1 byte class (nearest prototype). */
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
    int n_proto = hd[1], d = hd[2], C = hd[3];
    if (C != 10 || n_proto <= 0 || d <= 0 || nw != 16 + 4L * n_proto * d + n_proto) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *plabels = (const unsigned char *)(protos + (long)n_proto * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *diff = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f; unsigned char best_label = 0;
        for (int p = 0; p < n_proto; p++) {
            const float *pr = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float dval = pr[j] - (float)xi[j];
                dist += dval * dval;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_label = plabels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```