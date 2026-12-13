```hypothesis
Family: label-proto (per-class k-means prototypes, nearest-prototype classification).
Why: Optdigits 8x8 pixels have non-linear class boundaries; 5 prototypes per class (50 total) capture multi-modal digit shapes while staying fast (3200 FMA/item). Beats linear's single hyperplane per class.
Failure: If dev accuracy ≤ 0.9613 (linear) or Ir/item > 15000 (costlier than label-mlp16).
```
```python
import json, struct, sys

import numpy as np

SEED = 1
N_PROTO_PER_CLASS = 5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng, max_iter=100):
    n = X.shape[0]
    centroids = np.zeros((k, X.shape[1]), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - centroids[:i])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(max_iter):
        dist2 = np.sum((X[:, None] - centroids)**2, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k)
        for j in range(n):
            c = labels[j]
            new_centroids[c] += X[j]
            counts[c] += 1
        for i in range(k):
            if counts[i] > 0:
                new_centroids[i] /= counts[i]
            else:
                new_centroids[i] = centroids[i]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y_bytes = b"".join(records(sys.argv[3]))
    y = np.frombuffer(y_bytes, dtype=np.uint8)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    X_norm = X / 16.0

    all_prototypes = []
    all_labels = []
    for c in range(C):
        mask = (y == c)
        Xc = X_norm[mask]
        if len(Xc) == 0:
            continue
        k = min(N_PROTO_PER_CLASS, len(Xc))
        protos = kmeans(Xc, k, rng)
        all_prototypes.append(protos)
        all_labels.append(np.full(k, c, dtype=np.uint8))

    prototypes = np.vstack(all_prototypes).astype(np.float32)
    labels = np.concatenate(all_labels).astype(np.uint8)
    P = prototypes.shape[0]

    magic = 0x50524F54
    out = struct.pack("<4i", magic, P, d, C)
    out += prototypes.tobytes()
    out += labels.tobytes()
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int P = hd[1], d = hd[2], C = hd[3];
    if (P < 1 || P > 1000 || d != 64 || C != 10) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + (long)P * d * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *plabels = (const unsigned char *)(protos + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in = malloc(d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) in[j] = xi[j] / 16.0f;
        float best_dist = 1e30f; unsigned char best_label = 0;
        for (int p = 0; p < P; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = in[j] - proto[j];
                dist += diff * diff;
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