```hypothesis
label-proto: per-class k-means prototypes (1-3 per class, chosen on tuning split). Captures multi-modal
digit styles (e.g. open/closed 4) with non-linear boundaries. Beats linear (0.9613) near k-NN
(0.9718) at ~1k Ir/item (200x faster than k-NN). Fails if 286 samples/class too few for stable
prototypes or if linear decision boundaries suffice.
```
```python
import json, struct, sys
import numpy as np


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(X_class, m, seed=1, max_iter=100):
    """Deterministic k-means for one class. X_class: (n, d) float32."""
    n, d = X_class.shape
    if n <= m:
        protos = X_class[:m].copy()
        if len(protos) < m:
            protos = np.vstack([protos, np.tile(protos[-1:], (m - len(protos), 1))])
        return protos

    rng = np.random.default_rng(seed)
    indices = np.linspace(0, n - 1, m, dtype=int)
    centroids = X_class[indices].copy()

    for _ in range(max_iter):
        diff = X_class[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        labels = np.argmin(dist2, axis=1)

        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(m, dtype=np.int32)
        for i in range(n):
            c = labels[i]
            new_centroids[c] += X_class[i]
            counts[c] += 1
        for c in range(m):
            if counts[c] > 0:
                new_centroids[c] /= counts[c]
            else:
                new_centroids[c] = X_class[rng.integers(n)]

        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])

    d = card["input"]["bytes"]
    C = card["classes"]

    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d).astype(np.float32)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n = len(X)

    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    best_m = 1
    best_acc = -1.0

    for m in [1, 2, 3]:
        protos = []
        proto_labels = []
        for c in range(C):
            Xc = X_train[y_train == c]
            if len(Xc) == 0:
                protos.append(np.zeros((m, d), np.float32))
            else:
                protos.append(kmeans_class(Xc, m, seed=c + 1))
            proto_labels.extend([c] * m)
        protos = np.vstack(protos)
        proto_labels = np.array(proto_labels, np.int64)

        correct = 0
        for i in range(len(X_tune)):
            x = X_tune[i]
            diff = protos - x[None, :]
            dist2 = np.sum(diff * diff, axis=1)
            pred = proto_labels[np.argmin(dist2)]
            if pred == y_tune[i]:
                correct += 1
        acc = correct / len(X_tune)
        if acc > best_acc:
            best_acc = acc
            best_m = m

    protos = []
    proto_labels = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            protos.append(np.zeros((best_m, d), np.float32))
        else:
            protos.append(kmeans_class(Xc, best_m, seed=c + 1))
        proto_labels.extend([c] * best_m)
    protos = np.vstack(protos)
    proto_labels = np.array(proto_labels, np.int64)

    magic = 0x50524F54
    out = struct.pack("<4i", magic, d, C, best_m)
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
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], m = hd[3];
    int nprotos = C * m;
    if (C < 1 || C > 256 || m < 1 || m > 10 || d != 64) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 16 + (long)nprotos * d * 4 + nprotos;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *protos = (float *)(wb + 16);
    unsigned char *plabels = wb + 16 + (long)nprotos * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_dist = 1e30f;
        int best_idx = 0;
        for (int p = 0; p < nprotos; p++) {
            float dist = 0.0f;
            const float *proto = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = p;
            }
        }
        pred = plabels[best_idx];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```