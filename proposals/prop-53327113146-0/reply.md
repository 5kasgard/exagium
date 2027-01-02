```hypothesis
label-lvq: Learning Vector Quantization with 4 prototypes/class (40 total). LVQ is a classic prototype-based classifier well-suited for low-dimensional ordinal data like 8x8 digit images. It captures non-linear boundaries via multiple prototypes per class while maintaining extremely fast inference (40×64=2560 multiply-adds/item). Expected: >0.98 accuracy at ~8k instructions/item, beating GBT on both metrics. Failure would be <0.975 accuracy or >20k instructions/item.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, numpy+stdlib only.
Exports: magic 0x4C565131, n_proto, n_feat, n_class; float32 proto[n_proto][n_feat]; uint8 proto_class[n_proto]."""
import json, struct, sys

import numpy as np

SEED = 1
PROTOS_PER_CLASS = 4
EPOCHS = 50
ALPHA_START, ALPHA_END = 0.1, 0.01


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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 10

    # Normalize to [0,1]
    Xf = X.astype(np.float32) / 16.0

    rng = np.random.default_rng(SEED)
    n_proto = PROTOS_PER_CLASS * C
    protos = np.zeros((n_proto, d), dtype=np.float32)
    proto_class = np.zeros(n_proto, dtype=np.uint8)

    # Initialize: pick PROTOS_PER_CLASS random samples per class
    p_idx = 0
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(PROTOS_PER_CLASS, len(idx)), replace=False)
        protos[p_idx:p_idx + len(chosen)] = Xf[chosen]
        proto_class[p_idx:p_idx + len(chosen)] = c
        p_idx += len(chosen)
    # If any class had fewer samples, fill remaining with noise around mean
    if p_idx < n_proto:
        for c in range(C):
            while p_idx < n_proto and proto_class[p_idx] == 0:
                protos[p_idx] = rng.normal(0.5, 0.1, d).astype(np.float32).clip(0, 1)
                proto_class[p_idx] = c
                p_idx += 1

    # Precompute prototype squared norms
    proto_sq = np.sum(protos * protos, axis=1)

    # LVQ1 training
    for ep in range(EPOCHS):
        alpha = ALPHA_START * (ALPHA_END / ALPHA_START) ** (ep / (EPOCHS - 1))
        order = rng.permutation(n)
        for i in order:
            x = Xf[i]
            target = y[i]
            # Squared distances: ||x||^2 - 2 x·p + ||p||^2
            x_sq = np.dot(x, x)
            dots = protos @ x
            dists = x_sq - 2 * dots + proto_sq
            winner = int(np.argmin(dists))
            winner_class = proto_class[winner]
            if winner_class == target:
                protos[winner] += alpha * (x - protos[winner])
            else:
                protos[winner] -= alpha * (x - protos[winner])
            # Update squared norm
            proto_sq[winner] = np.dot(protos[winner], protos[winner])

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, n_proto, d, C)
    out += protos.astype("<f4").tobytes()
    out += proto_class.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (pixel counts 0..16). Output: 1-byte class index.
 * Weights format: magic 0x4C565131, n_proto, n_feat, n_class; float32 proto[n_proto][n_feat]; uint8 proto_class[n_proto]. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_proto = hd[1], d = hd[2], C = hd[3];
    if (d != 64 || C != 10 || n_proto <= 0 || n_proto > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)n_proto * d * 4 + n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_class = (const unsigned char *)protos + (long)n_proto * d * 4;

    // Precompute prototype squared norms
    float *proto_sq = malloc(sizeof(float) * n_proto);
    for (int i = 0; i < n_proto; i++) {
        float sum = 0.0f;
        const float *p = protos + (long)i * d;
        for (int j = 0; j < d; j++) sum += p[j] * p[j];
        proto_sq[i] = sum;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(sizeof(float) * d);
    float *dots = malloc(sizeof(float) * n_proto);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [0,1] and compute x_sq
        float x_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xi[j] * (1.0f / 16.0f);
            x_f[j] = v;
            x_sq += v * v;
        }

        // Compute dot products with all prototypes
        for (int p = 0; p < n_proto; p++) {
            float sum = 0.0f;
            const float *pr = protos + (long)p * d;
            for (int j = 0; j < d; j++) sum += pr[j] * x_f[j];
            dots[p] = sum;
        }

        // Find nearest prototype (minimum squared distance)
        int best_p = 0;
        float best_dist = x_sq - 2.0f * dots[0] + proto_sq[0];
        for (int p = 1; p < n_proto; p++) {
            float dist = x_sq - 2.0f * dots[p] + proto_sq[p];
            if (dist < best_dist) {
                best_dist = dist;
                best_p = p;
            }
        }

        unsigned char pred = proto_class[best_p];
        put_rec(stdout, &pred, 1);
    }

    return 0;
}
```