```hypothesis
Family: label-proto (LVQ prototype classifier). Optdigits digits have multiple writing styles per class (e.g., open/closed '4'); prototypes capture this multi-modality better than a single linear separator. The model is equivalent to a linear layer with K=20 prototype outputs (2 per class) followed by a fixed prototype-to-class mapping, so inference uses the same fast table-lookup pattern as label-linear (~2x cost, ~10k Ir/item). Expected dev accuracy > 0.9613 (label-linear). Failure if dev accuracy ≤ 0.9613 at K=20 or inference cost > 15k Ir/item without accuracy gain.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
K = 20
LVQ_EPOCHS = 20
ALPHA_START = 0.1
ALPHA_END = 0.001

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize 2 prototypes per class via k-means++ on class samples
    proto_list, proto_class_list = [], []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        centers = [Xc[rng.integers(len(Xc))].astype(np.float32)]
        for _ in range(1, 2):
            diffs = Xc[:, None] - np.array(centers)
            dists = np.min(np.sum(diffs * diffs, axis=2), axis=1)
            probs = dists / dists.sum()
            idx = rng.choice(len(Xc), p=probs)
            centers.append(Xc[idx].astype(np.float32))
        for center in centers:
            proto_list.append(center)
            proto_class_list.append(c)
    proto = np.array(proto_list, dtype=np.float32)
    proto_class = np.array(proto_class_list, dtype=np.uint8)
    K_actual = len(proto)

    # LVQ training
    alpha = ALPHA_START
    decay = (ALPHA_END / ALPHA_START) ** (1.0 / LVQ_EPOCHS)
    for _ in range(LVQ_EPOCHS):
        order = rng.permutation(n)
        for i in order:
            x = X[i].astype(np.float32)
            yi = y[i]
            diffs = x - proto
            dists = np.sum(diffs * diffs, axis=1)
            k = np.argmin(dists)
            if proto_class[k] == yi:
                proto[k] += alpha * diffs[k]
            else:
                proto[k] -= alpha * diffs[k]
        alpha *= decay

    # Convert to table-lookup linear scores: score_k = sum_j (-2 * p_kj * x_j) + ||p_k||^2
    T = np.zeros((d, 256, K_actual), dtype=np.float32)
    for j in range(d):
        for k in range(K_actual):
            T[j, :, k] = -2.0 * proto[k, j] * np.arange(256, dtype=np.float32)
    b1 = np.sum(proto * proto, axis=1).astype(np.float32)

    # Write weights: magic, d, K, C; T[d][256][K]; b1[K]; proto_class[K]
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, K_actual, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += proto_class.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 10 || K <= 0 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * K + 4L * K + K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * K;
    const unsigned char *proto_class = (const unsigned char *)(b1 + K);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int kk = 0; kk < K; kk++) scores[kk] = b1[kk];
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) scores[kk] += tj[kk];
        }
        int best_k = 0;
        for (int kk = 1; kk < K; kk++) if (scores[kk] > scores[best_k]) best_k = kk;
        unsigned char pred = proto_class[best_k];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```