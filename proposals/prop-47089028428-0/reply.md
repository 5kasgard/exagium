```hypothesis
Family: label-lvq (Learning Vector Quantization). A small codebook of prototypes (3 per class = 30 total) is initialized
by k-means++ on each class (deterministic seed) and refined by LVQ1 with decaying learning rate. Inference computes
squared Euclidean distance to all prototypes and returns the class of the nearest. This captures non-linear boundaries
better than linear with only ~30*64=1920 multiply-adds per item (similar cost to linear). Fails if prototypes collapse
or if Euclidean distance on raw pixels is insufficient (dev accuracy <= 0.9613).
```

```python
import json, math, struct, sys

import numpy as np

PROTOS_PER_CLASS = 3
SEED = 1
LVQ_EPOCHS = 20
INIT_LR = 0.3
FINAL_LR = 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_plus_plus_init(X, y, n_classes, n_protos, rng):
    """Deterministic k-means++ per class to initialize prototypes."""
    protos = []
    proto_labels = []
    for c in range(n_classes):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        # Pick first prototype as mean
        idx = [0]
        cents = [Xc[0].astype(np.float32)]
        for _ in range(1, n_protos):
            if len(Xc) <= len(idx):
                # Duplicate with small noise if not enough samples
                cents.append(cents[-1] + rng.normal(0, 0.01, Xc.shape[1]).astype(np.float32))
                idx.append(idx[-1])
                continue
            # Compute distances to nearest centroid
            dists = np.min(np.sum((Xc[:, None] - np.array(cents))**2, axis=2), axis=1)
            # Choose next with probability proportional to distance^2
            probs = dists ** 2
            if probs.sum() == 0:
                probs = np.ones_like(probs)
            probs /= probs.sum()
            next_idx = rng.choice(len(Xc), p=probs)
            cents.append(Xc[next_idx].astype(np.float32))
            idx.append(next_idx)
        protos.extend(cents)
        proto_labels.extend([c] * n_protos)
    return np.array(protos, dtype=np.float32), np.array(proto_labels, dtype=np.int64)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize prototypes
    protos, proto_labels = kmeans_plus_plus_init(X, y, C, PROTOS_PER_CLASS, rng)
    n_protos = protos.shape[0]

    # Convert X to float32 for training
    Xf = X.astype(np.float32)

    # LVQ1 training
    for epoch in range(LVQ_EPOCHS):
        lr = INIT_LR * (FINAL_LR / INIT_LR) ** (epoch / (LVQ_EPOCHS - 1)) if LVQ_EPOCHS > 1 else INIT_LR
        order = rng.permutation(n)
        for idx in order:
            x = Xf[idx]
            target = y[idx]
            # Find nearest prototype
            diffs = protos - x
            dists = np.sum(diffs * diffs, axis=1)
            best = np.argmin(dists)
            if proto_labels[best] == target:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])

    # Save weights: magic, d, n_protos, C, then protos (n_protos * d float32), then labels (n_protos uint8)
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, n_protos, C)
    out += protos.astype("<f4").tobytes()
    out += proto_labels.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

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
    int d = hd[1], n_protos = hd[2], C = hd[3];
    long expected = 16L + 4L * d * n_protos + n_protos;
    if (C < 1 || C > 256 || nw != expected) {
        fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_labels = (const unsigned char *)(protos + (long)n_protos * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = FLT_MAX;
        unsigned char best_label = 0;
        for (int p = 0; p < n_protos; p++) {
            const float *w = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - w[j];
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