```hypothesis
Family: label-proto (per-class k-means prototypes). Optdigits has only 64 ordinal features (0-16) and 10 classes; a small set of prototypes per class captures intra-class variation (writing styles) with a simple nearest-prototype rule. Training: deterministic k-means++ (fixed seed) per class, K=3 prototypes/class (30 total). Inference: compute squared Euclidean distance to all 30 prototypes, assign class of nearest. Expected dev accuracy ≥ 0.965 (beats label-linear 0.9613) at ~2000 multiply-adds/item (well below label-linear's 5058 Ir/item). Failure sign: accuracy < 0.955 or Ir/item > 8000.
```
```python
import json, math, struct, sys
import numpy as np

K_PER_CLASS = 3
SEED = 1
KMEANS_MAX_ITER = 100
KMEANS_TOL = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_pp_init(X, k, rng):
    n = X.shape[0]
    idx = rng.integers(n)
    centroids = [X[idx].copy()]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for _ in range(1, k):
        d = ((X - centroids[-1]) ** 2).sum(axis=1)
        np.minimum(dist2, d, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids.append(X[idx].copy())
    return np.stack(centroids)

def kmeans(X, k, rng, max_iter=KMEANS_MAX_ITER, tol=KMEANS_TOL):
    C = kmeans_pp_init(X, k, rng)
    for _ in range(max_iter):
        diff = X[:, None, :] - C[None, :, :]
        dist2 = (diff ** 2).sum(axis=2)
        labels = dist2.argmin(axis=1)
        newC = np.stack([X[labels == j].mean(axis=0) if (labels == j).any() else C[j] for j in range(k)])
        if np.linalg.norm(newC - C) < tol:
            break
        C = newC
    return C

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    prototypes = []
    proto_classes = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        k = min(K_PER_CLASS, len(Xc))
        Cc = kmeans(Xc, k, rng)
        prototypes.append(Cc)
        proto_classes.extend([c] * k)

    P = np.vstack(prototypes).astype(np.float32)  # (P, d)
    pc = np.array(proto_classes, dtype=np.uint8)  # (P,)
    n_proto = P.shape[0]

    # Write weights: magic, d, n_proto, C, then P (row-major float32), then pc (uint8)
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, n_proto, C)
    out += P.tobytes()
    out += pc.tobytes()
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int n_proto = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (C < 1 || C > 256 || n_proto < 1 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)n_proto * d * 4 + n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *P = (const float *)(wb + 16);
    const unsigned char *pc = wb + 16 + (long)n_proto * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * n_proto);
    float *xvec = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xvec[j] = (float)xi[j];
        for (int p = 0; p < n_proto; p++) {
            const float *pr = P + (long)p * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xvec[j] - pr[j];
                sum += diff * diff;
            }
            dist[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < n_proto; p++) if (dist[p] < dist[best_p]) best_p = p;
        unsigned char best = pc[best_p];
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```