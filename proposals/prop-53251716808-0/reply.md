```hypothesis
Family: label-lvq (Learning Vector Quantization). Prototype-based classifier with 20 prototypes per class (200 total), trained by LVQ2.1. Expect >0.985 dev accuracy at ~12k Ir/item (beats label-gbdt 0.9791/41k and label-mlp16 0.9770/8.7k). Failure: if prototypes collapse or LVQ cannot separate classes better than MLP, accuracy <0.975.
```

```python
"""LVQ family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
LVQ2.1 with 20 prototypes/class, window rule. Deterministic (seed 1)."""
import json, math, struct, sys
import numpy as np

PROTOS_PER_CLASS = 20
SEED = 1
EPOCHS = 50
ALPHA0 = 0.05
WINDOW = 0.3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def lvq21_update(protos, proto_labels, x, y, alpha, window):
    """LVQ2.1 update: if x in window between closest correct and incorrect, move both."""
    dists = np.sum((protos - x) ** 2, axis=1)
    idx = np.argsort(dists)
    best, second = idx[0], idx[1]
    y_best, y_second = proto_labels[best], proto_labels[second]
    if y_best == y and y_second != y:
        d1, d2 = dists[best], dists[second]
        if d1 > 0 and d2 > 0:
            ratio = min(d1, d2) / max(d1, d2)
            if ratio > (1 - window) / (1 + window):
                protos[best] += alpha * (x - protos[best])
                protos[second] -= alpha * (x - protos[second])
    elif y_best != y and y_second == y:
        d1, d2 = dists[best], dists[second]
        if d1 > 0 and d2 > 0:
            ratio = min(d1, d2) / max(d1, d2)
            if ratio > (1 - window) / (1 + window):
                protos[best] -= alpha * (x - protos[best])
                protos[second] += alpha * (x - protos[second])

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Initialize prototypes: per-class k-means++ style (deterministic)
    protos = []
    proto_labels = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            # fallback: random noise
            for _ in range(PROTOS_PER_CLASS):
                protos.append(rng.uniform(0, 16, d).astype(np.float32))
                proto_labels.append(c)
            continue
        # Pick first prototype as class mean
        centroids = [Xc.mean(axis=0)]
        for _ in range(1, PROTOS_PER_CLASS):
            # Deterministic: pick point farthest from existing centroids
            dists = np.min(np.sum((Xc[:, None] - np.array(centroids)) ** 2, axis=2), axis=1)
            next_idx = int(np.argmax(dists))
            centroids.append(Xc[next_idx])
        protos.extend(centroids)
        proto_labels.extend([c] * PROTOS_PER_CLASS)

    protos = np.array(protos, dtype=np.float32)
    proto_labels = np.array(proto_labels, dtype=np.int64)
    M = len(protos)

    # Training
    n = X.shape[0]
    for epoch in range(EPOCHS):
        alpha = ALPHA0 * (1.0 - epoch / EPOCHS)
        order = rng.permutation(n)
        for i in order:
            lvq21_update(protos, proto_labels, X[i], y[i], alpha, WINDOW)

    # Export: magic, d, M, C, then M*d floats (prototypes), then M bytes (labels)
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, M, C)
    out += protos.astype("<f4").tobytes()
    out += proto_labels.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* LVQ family for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, class of nearest prototype. */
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
    int d = hd[1], M = hd[2], C = hd[3];
    if (d <= 0 || M <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * M * d + M;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_labels = (const unsigned char *)(protos + (long)M * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best_label = 0;
        for (int m = 0; m < M; m++) {
            const float *p = protos + (long)m * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xi[j] - p[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_label = proto_labels[m];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```