```hypothesis
Family: label-lvq (Learning Vector Quantization). Optdigits has multiple modes per digit (writing styles); LVQ learns a few prototypes per class to model non-linear boundaries while keeping inference at ~20*64 multiply-adds (far below label-linear's 5058 Ir/item). Training is deterministic (fixed seed, single-threaded LVQ1 with k-means++ init). Fails if dev accuracy <= 0.9613 or Ir/item >= 5058.
```

```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Per-feature z-scoring on train, then LVQ1 with 2 prototypes/class.
Weights: magic 0x4C565131, d, P, C; float32 mean[d], inv_std[d]; float32 proto[P][d]; uint8 proto_cls[P]."""
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 2
LVQ_EPOCHS = 20
LR_START = 0.1
LR_END = 0.01

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_pp_init(X, k, rng):
    n, d = X.shape
    centroids = np.empty((k, d), dtype=X.dtype)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - centroids[:i])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Per-feature z-scoring on train
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes - mu) / sd).astype(np.float32)

    # Initialize prototypes: 2 per class via k-means++ on class subset
    P = PROTOS_PER_CLASS * C
    protos = np.empty((P, d), dtype=np.float32)
    proto_cls = np.empty(P, dtype=np.uint8)
    p_idx = 0
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            # fallback: random from global
            protos[p_idx:p_idx+PROTOS_PER_CLASS] = rng.uniform(-1, 1, (PROTOS_PER_CLASS, d)).astype(np.float32)
        elif len(Xc) <= PROTOS_PER_CLASS:
            protos[p_idx:p_idx+len(Xc)] = Xc[:PROTOS_PER_CLASS]
            if len(Xc) < PROTOS_PER_CLASS:
                protos[p_idx+len(Xc):p_idx+PROTOS_PER_CLASS] = Xc[rng.integers(len(Xc), size=PROTOS_PER_CLASS-len(Xc))]
        else:
            protos[p_idx:p_idx+PROTOS_PER_CLASS] = kmeans_pp_init(Xc, PROTOS_PER_CLASS, rng)
        proto_cls[p_idx:p_idx+PROTOS_PER_CLASS] = c
        p_idx += PROTOS_PER_CLASS

    n = X.shape[0]
    order = np.arange(n)
    for epoch in range(LVQ_EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, LVQ_EPOCHS - 1))
        rng.shuffle(order)
        for i in order:
            xi = X[i]
            yi = y[i]
            # squared Euclidean distances
            dist2 = np.sum((protos - xi)**2, axis=1)
            j = int(np.argmin(dist2))
            p_cls = proto_cls[j]
            if p_cls == yi:
                protos[j] += lr * (xi - protos[j])
            else:
                protos[j] -= lr * (xi - protos[j])

    # Pack weights
    inv_sd = (1.0 / sd).astype(np.float32)
    magic = 0x4C565131  # "LVQ1"
    hdr = struct.pack("<4i", magic, d, P, C)
    body = mu.astype("<f4").tobytes() + inv_sd.astype("<f4").tobytes()
    body += protos.astype("<f4").tobytes()
    body += proto_cls.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights: magic 0x4C565131, int32 d, P, C; float32 mean[d], inv_std[d]; float32 proto[P][d]; uint8 proto_cls[P].
 * For each item: normalize with mean/inv_std, find nearest prototype (squared L2), output its class. */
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
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + (long)d * 2 * 4 + (long)P * d * 4 + (long)P * 1;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *proto = inv_std + d;
    const unsigned char *proto_cls = (const unsigned char *)(proto + (long)P * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        float best_dist = 1e30f;
        unsigned char best_cls = 0;
        for (int p = 0; p < P; p++) {
            const float *w = proto + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - w[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_cls = proto_cls[p];
            }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```