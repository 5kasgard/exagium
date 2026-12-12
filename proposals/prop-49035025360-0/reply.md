```hypothesis
Prototype-based classifier (label-proto): store K=3 centroids per class via deterministic k-means on raw 0–16 pixel values; classify by nearest centroid (max dot − ½|centroid|²). Beats label-linear (96.1%) by modeling multi-modal writing styles per digit with ~1920 FLOPs/item (30 centroids × 64 dims). Fails if dev accuracy < 96% (no gain over linear).
```
```python
import json, struct, sys

import numpy as np

K = 3
SEED = 1
MAX_ITER = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, seed, max_iter):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if n <= K:
        idx = np.arange(n)
        if n < K:
            idx = np.concatenate([idx, rng.choice(n, K - n, replace=True)])
        return X[idx].astype(np.float32)
    idx = rng.permutation(n)[:K]
    centroids = X[idx].copy().astype(np.float32)
    for _ in range(max_iter):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            k = assign[i]
            new_centroids[k] += X[i]
            counts[k] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centroids[k] /= counts[k]
            else:
                new_centroids[k] = X[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    all_centroids = np.zeros((C, K, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            all_centroids[c] = 0
        else:
            all_centroids[c] = kmeans(Xc, K, SEED + c * 1000, MAX_ITER)

    norms = 0.5 * np.sum(all_centroids * all_centroids, axis=2)

    magic = 0x544F5250
    out = struct.pack("<4i", magic, d, C, K)
    out += all_centroids.astype("<f4").tobytes()
    out += norms.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 256 || d != 64) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16L + 4L * C * K * d + 4L * C * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *centroids = (const float *)(hd + 4);
    const float *norms = centroids + (long)C * K * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (float)xi[j];

        for (int c = 0; c < C; c++) {
            float best = -1e30f;
            for (int kk = 0; kk < K; kk++) {
                const float *cent = centroids + ((long)c * K + kk) * d;
                float dot = 0.0f;
                for (int j = 0; j < d; j++) dot += xf[j] * cent[j];
                float score = dot - norms[(long)c * K + kk];
                if (score > best) best = score;
            }
            scores[c] = best;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```