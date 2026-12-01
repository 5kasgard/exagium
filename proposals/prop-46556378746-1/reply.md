```hypothesis
Family: label-proto (prototype classifier with k-means per class). Each class gets 3 prototypes (30 total) in z-scored pixel space; inference picks the nearest prototype by squared L2 distance. This captures multi-modal digit shapes (e.g., open vs closed '4') that a single linear boundary cannot, while staying extremely fast: ~30*64=1920 FLOPs/item. If dev accuracy ≤ 0.965 (label-linear is 0.9613) the approach fails for this task.
```
```python
"""label-proto: prototype classifier with per-class k-means.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x50524F54, d, C, P
  float32 mean[d], std[d]
  float32 proto[C*P][d]
  uint8   proto_class[C*P]"""
import json, struct, sys
import numpy as np

SEED = 1
P = 3            # prototypes per class
KMEANS_ITERS = 100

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

    # z-score per feature (all ordinal)
    Xf = X.astype(np.float64)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Xf - mu) / sd

    # per-class k-means
    protos = []
    proto_cls = []
    for c in range(C):
        Zc = Z[y == c]
        if len(Zc) == 0:
            # fallback: use global mean
            centroids = np.tile(Z.mean(axis=0), (P, 1))
        elif len(Zc) <= P:
            centroids = np.vstack([Zc, np.tile(Zc.mean(axis=0), (P - len(Zc), 1))])
        else:
            # k-means++ init (deterministic)
            idx = [rng.integers(len(Zc))]
            for _ in range(P - 1):
                dist2 = np.min(np.sum((Zc[:, None] - Zc[idx]) ** 2, axis=2), axis=1)
                probs = dist2 / dist2.sum()
                idx.append(rng.choice(len(Zc), p=probs))
            centroids = Zc[idx].copy()
            # Lloyd iterations
            for _ in range(KMEANS_ITERS):
                dist2 = np.sum((Zc[:, None] - centroids) ** 2, axis=2)
                assign = dist2.argmin(axis=1)
                new_centroids = np.zeros_like(centroids)
                counts = np.zeros(P, dtype=np.int64)
                for i, a in enumerate(assign):
                    new_centroids[a] += Zc[i]
                    counts[a] += 1
                for j in range(P):
                    if counts[j] > 0:
                        centroids[j] = new_centroids[j] / counts[j]
        protos.append(centroids.astype(np.float32))
        proto_cls.append(np.full(P, c, dtype=np.uint8))

    protos = np.vstack(protos)          # (C*P, d)
    proto_cls = np.concatenate(proto_cls)  # (C*P,)

    # write weights
    magic = 0x50524F54  # "PROT"
    out = struct.pack("<4i", magic, d, C, P)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += proto_cls.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (nearest prototype). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    if (d <= 0 || C <= 0 || C > 256 || P <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int NP = C * P;
    long need = 16L + 4L * d * 2 + 4L * NP * d + NP;
    if (nw != need) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, need); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *sd = mean + d;
    const float *proto = (const float *)(sd + d);
    const unsigned char *proto_cls = (const unsigned char *)(proto + (long)NP * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / sd[j];
        float best_dist = 1e30f; unsigned char best_cls = 0;
        for (int p = 0; p < NP; p++) {
            float dist = 0.0f;
            const float *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_cls = proto_cls[p]; }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```