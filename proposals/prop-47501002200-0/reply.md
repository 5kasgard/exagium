```hypothesis
We propose a "label-poly2" family: expand the 64 ordinal pixel counts into all pairwise products (including squares) plus the original features, then train a linear classifier. This captures feature interactions (e.g., stroke intersections) that a linear model misses, while keeping inference fast (O(d²) operations, ~2144 features). If dev accuracy does not exceed label-linear's 0.9613, the family does not justify its extra cost.
```

```python
"""label-poly2: polynomial features degree 2 + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x504F4C32, d, D, C; float32 means[d], stds[d], W[D][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2" in little-endian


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

    # z-score each feature (all ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # upper triangle indices (including diagonal) for pairwise products
    idx_i, idx_j = np.triu_indices(d)
    D = d + len(idx_i)  # original + pairwise
    # Build expanded feature matrix
    n = Z.shape[0]
    Phi = np.empty((n, D), dtype=np.float32)
    Phi[:, :d] = Z
    # pairwise products
    Phi[:, d:] = Z[:, idx_i] * Z[:, idx_j]

    # Linear model on Phi
    W = np.zeros((D, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ W + b
            g = softmax_grad(logits, yy)
            grad_W = phi.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    # magic, d, D, C
    out = struct.pack("<4i", MAGIC, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d from weights). Output: one byte class index.
 * Weights format: magic(0x504F4C32), d, D, C; float32 means[d], stds[d], W[D][C], b[C].
 * D = d + d*(d+1)/2. Inference: z-score, compute pairwise products, linear score. */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * D * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *means = (const float *)(hd + 4);
    const float *stds  = means + d;
    const float *W     = stds + d;
    const float *b     = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute upper triangle indices (i <= j)
    int pair_count = D - d;
    int *idx_i = malloc(pair_count * sizeof(int));
    int *idx_j = malloc(pair_count * sizeof(int));
    int p = 0;
    for (int i = 0; i < d; i++) {
        for (int j = i; j < d; j++) {
            idx_i[p] = i;
            idx_j[p] = j;
            p++;
        }
    }

    float *z = malloc(d * sizeof(float));
    float *phi = malloc(D * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long rec = 0; rec < N; rec++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", rec, k, d); return 3; }

        // z-score
        for (int i = 0; i < d; i++) {
            z[i] = (xi[i] - means[i]) / stds[i];
        }
        // original features
        memcpy(phi, z, d * sizeof(float));
        // pairwise products
        for (int t = 0; t < pair_count; t++) {
            phi[d + t] = z[idx_i[t]] * z[idx_j[t]];
        }
        // linear scores
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < D; f++) {
                sum += phi[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(idx_i); free(idx_j); free(z); free(phi); free(scores);
    if (x) free(x);
    return 0;
}
```