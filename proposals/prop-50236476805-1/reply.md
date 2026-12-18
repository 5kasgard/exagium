```hypothesis
Prototype-based classifier (label-proto): learn 4 prototypes per class via deterministic k-means on z-scored 64-byte windows. Anomalies are localized temporal patterns (spikes, level shifts, frequency changes) that prototypes capture better than a linear boundary. Inference computes 8 squared L2 distances (512 FLOPs) and picks the nearest prototype's class. If dev accuracy ≤ label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 4
KMEANS_ITERS = 50
KMEANS_RESTARTS = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng, iters=KMEANS_ITERS):
    n, d = X.shape
    best_centroids = None
    best_inertia = float('inf')
    for _ in range(KMEANS_RESTARTS):
        idx = rng.choice(n, k, replace=False)
        centroids = X[idx].copy()
        for _ in range(iters):
            diff = X[:, None, :] - centroids[None, :, :]
            dist2 = np.sum(diff * diff, axis=2)
            assign = np.argmin(dist2, axis=1)
            new_centroids = np.zeros_like(centroids)
            counts = np.zeros(k, dtype=np.int32)
            for i in range(n):
                c = assign[i]
                new_centroids[c] += X[i]
                counts[c] += 1
            for c in range(k):
                if counts[c] > 0:
                    new_centroids[c] /= counts[c]
                else:
                    new_centroids[c] = X[rng.integers(n)]
            if np.allclose(centroids, new_centroids):
                centroids = new_centroids
                break
            centroids = new_centroids
        inertia = 0.0
        for i in range(n):
            c = assign[i]
            inertia += np.sum((X[i] - centroids[c]) ** 2)
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids.copy()
    return best_centroids

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    protos = []
    proto_labels = []
    for c in range(C):
        Zc = Z[y == c]
        if len(Zc) == 0:
            centroids = rng.uniform(-3, 3, (PROTOS_PER_CLASS, d)).astype(np.float32)
        else:
            centroids = kmeans(Zc, PROTOS_PER_CLASS, rng)
        protos.append(centroids)
        proto_labels.extend([c] * PROTOS_PER_CLASS)
    protos = np.vstack(protos).astype(np.float32)
    proto_labels = np.array(proto_labels, dtype=np.uint8)

    magic = 0x50524F54
    P = protos.shape[0]
    out = struct.pack("<4i", magic, d, P, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += proto_labels.tobytes()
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
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || C != 2 || P != 8 || nw != 16 + 4L * (2L * d + (long)P * d + P)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *protos = sd + d;
    const unsigned char *proto_labels = (const unsigned char *)(protos + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        float best_dist2 = 1e30f;
        unsigned char best_label = 0;
        for (int p = 0; p < P; p++) {
            const float *proto = protos + (long)p * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - proto[j];
                dist2 += diff * diff;
            }
            if (dist2 < best_dist2) {
                best_dist2 = dist2;
                best_label = proto_labels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```