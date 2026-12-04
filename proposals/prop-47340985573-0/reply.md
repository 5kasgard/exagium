```hypothesis
Family: label-lvq (Learning Vector Quantization with 3 prototypes/class).
Why: Optdigits has non-linear class boundaries; LVQ places multiple prototypes per class to model multi-modal distributions, beating linear (0.9613) with only ~3x inference cost (~15k Ir/item).
Failure: Dev accuracy ≤ 0.9613 or instructions/item > 20000.
```
```python
"""label-lvq: Learning Vector Quantization for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread. Z-scores ordinal features, trains LVQ1 with
3 prototypes per class, 20 epochs, linear LR decay 0.1->0.01. Exports prototypes in
z-scored space: magic 0x4C565131, d, K, C; float32 mean[d], std[d], proto[C*K][d], u8 class[C*K]."""
import json, struct, sys
import numpy as np

SEED = 42
K_PER_CLASS = 3
EPOCHS = 20
LR_INIT, LR_FINAL = 0.1, 0.01

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert n == y.shape[0]

    rng = np.random.default_rng(SEED)

    # Z-score ordinal features (all are ordinal)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xz = ((X - mu) / sd).astype(np.float32)

    # Initialize prototypes: K_PER_CLASS random samples per class
    prototypes = []
    proto_classes = []
    for c in range(C):
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=K_PER_CLASS, replace=False)
        for j in chosen:
            prototypes.append(Xz[j].copy())
            proto_classes.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)  # (P, d)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    P = prototypes.shape[0]

    # LVQ1 training
    for epoch in range(EPOCHS):
        alpha = LR_INIT * (1 - epoch / EPOCHS) + LR_FINAL * (epoch / EPOCHS)
        order = rng.permutation(n)
        for idx in order:
            x = Xz[idx]
            target = y[idx]
            # Find nearest prototype (squared Euclidean)
            diff = prototypes - x  # (P, d)
            dist2 = np.sum(diff * diff, axis=1)
            best = int(np.argmin(dist2))
            if proto_classes[best] == target:
                prototypes[best] += alpha * (x - prototypes[best])
            else:
                prototypes[best] -= alpha * (x - prototypes[best])

    # Write weights
    # magic, d, K, C; mean[d], std[d]; prototypes[P][d]; proto_classes[P]
    magic = 0x4C565131  # "LVQ1" little-endian
    P = C * K_PER_CLASS
    expected = 16 + 4 * d * 2 + 4 * P * d + P
    out = bytearray()
    out += struct.pack("<4i", magic, d, K_PER_CLASS, C)
    out += np.asarray(mu, dtype=np.float32).tobytes()
    out += np.asarray(sd, dtype=np.float32).tobytes()
    out += prototypes.astype(np.float32).tobytes()
    out += proto_classes.tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (argmin squared Euclidean distance to prototypes).
 * Weights format: magic 0x4C565131, int32 d, K, C; float32 mean[d], std[d], proto[P][d], uint8_t class[P] (P=C*K). */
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
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    int P = C * K;
    size_t expected = 16 + (size_t)4 * d * 2 + (size_t)4 * P * d + (size_t)P;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std  = mean + d;
    const float *proto = (const float *)(std + d);
    const unsigned char *pclass = (const unsigned char *)(proto + (size_t)P * d);

    /* Precompute prototype squared norms */
    float *pnorm2 = (float *)malloc(sizeof(float) * P);
    for (int i = 0; i < P; i++) {
        float sum = 0.0f;
        const float *p = proto + (size_t)i * d;
        for (int j = 0; j < d; j++) sum += p[j] * p[j];
        pnorm2[i] = sum;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xz = (float *)malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* Z-score */
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float s = std[j];
            xz[j] = (v - mean[j]) / (s != 0.0f ? s : 1.0f);
        }
        /* Compute ||xz||^2 */
        float xnorm2 = 0.0f;
        for (int j = 0; j < d; j++) xnorm2 += xz[j] * xz[j];
        /* Find nearest prototype */
        float best_dist = 1e30f; int best_idx = 0;
        for (int p = 0; p < P; p++) {
            float dot = 0.0f;
            const float *pr = proto + (size_t)p * d;
            for (int j = 0; j < d; j++) dot += xz[j] * pr[j];
            float dist2 = xnorm2 + pnorm2[p] - 2.0f * dot;
            if (dist2 < best_dist) { best_dist = dist2; best_idx = p; }
        }
        unsigned char out = pclass[best_idx];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```