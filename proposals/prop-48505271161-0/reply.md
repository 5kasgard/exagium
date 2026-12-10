```hypothesis
Prototype-based classifier (label-proto) with 3 learned prototypes per class via per-class k-means
on z-scored pixels. Captures non-linear class boundaries better than linear models at similar
inference cost (~2k ops/item vs ~0.6k for linear). Fails if classes are linearly separable or
prototypes overfit the small training set (2867 items), showing no gain over label-linear.
```
```python
"""label-proto: prototype classifier (per-class k-means) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic(0x50524F54), d, K, C; float32 mean[d], std[d]; float32 proto[K*C][d]; uint8 proto_class[K*C]."""
import json, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 3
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

    # z-score per pixel (ordinal types only per card)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    prototypes = []
    proto_classes = []
    for c in range(C):
        Zc = Z[y == c]
        if len(Zc) == 0:
            # fallback: random prototypes near origin
            proto = rng.normal(0, 1, (K_PER_CLASS, d)).astype(np.float32)
        elif len(Zc) <= K_PER_CLASS:
            # not enough points, pad with noise
            proto = np.vstack([Zc, rng.normal(0, 0.1, (K_PER_CLASS - len(Zc), d))]).astype(np.float32)
        else:
            # k-means++ initialization
            idx = rng.integers(len(Zc))
            cents = [Zc[idx]]
            for _ in range(K_PER_CLASS - 1):
                dists = np.min(np.sum((Zc[:, None] - np.array(cents)[None])**2, axis=2), axis=1)
                probs = dists / dists.sum()
                idx = rng.choice(len(Zc), p=probs)
                cents.append(Zc[idx])
            cents = np.array(cents, dtype=np.float32)
            # Lloyd's algorithm
            for _ in range(KMEANS_ITERS):
                dists = np.sum((Zc[:, None] - cents[None])**2, axis=2)
                assign = np.argmin(dists, axis=1)
                new_cents = np.zeros_like(cents)
                counts = np.zeros(K_PER_CLASS, dtype=np.int32)
                for i, a in enumerate(assign):
                    new_cents[a] += Zc[i]
                    counts[a] += 1
                for k in range(K_PER_CLASS):
                    if counts[k] > 0:
                        cents[k] = new_cents[k] / counts[k]
            proto = cents
        prototypes.append(proto)
        proto_classes.extend([c] * K_PER_CLASS)

    prototypes = np.vstack(prototypes).astype(np.float32)  # (K*C, d)
    proto_classes = np.array(proto_classes, dtype=np.uint8)

    # write weights
    magic = 0x50524F54  # 'PROT'
    K = K_PER_CLASS
    out = struct.pack("<4i", magic, d, K, C)
    out += mu.astype(np.float32).tobytes()
    out += sd.astype(np.float32).tobytes()
    out += prototypes.tobytes()
    out += proto_classes.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: 1 byte class index (nearest prototype, first min wins).
 * Weights: magic(0x50524F54), int32 d, K, C; float32 mean[d], std[d]; float32 proto[K*C][d]; uint8 proto_class[K*C]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    int nproto = K * C;
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * nproto * d + nproto;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = std + d;
    const unsigned char *proto_class = (const unsigned char *)(proto + (long)nproto * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) znorm[j] = (xi[j] - mean[j]) / std[j];
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < nproto; p++) {
            const float *pr = proto + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = znorm[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```