```hypothesis
Family: label-poly2 (per-pixel quadratic extension of linear model).
Why: Optdigits pixels have non-linear intensity response (ink saturation); adding x^2 per pixel captures this with only 2x features (128 vs 64), keeping inference fast (2 table lookups/pixel).
Failure: If dev accuracy ≤ 0.9613 (label-linear), the task is linearly separable in pixel space or quadratic terms overfit the small training set.
```

```python
"""label-poly2: Linear model with per-pixel quadratic features for ordinal byte inputs.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x504F4C32, d, C; float32 T_lin[d][256][C], T_quad[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"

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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Build encodings: for each ordinal feature, two columns: normalized x and normalized x^2
    E_lin_list = []
    E_quad_list = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            # linear encoding
            E_lin = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256,1)
            # quadratic encoding
            E_quad = (((np.arange(256) - mu) / sd) ** 2)[:, None].astype(np.float32)  # (256,1)
        else:
            # categorical not expected, but handle
            vals = np.unique(X[:, j])
            E_lin = np.zeros((256, len(vals)), np.float32)
            E_lin[vals, np.arange(len(vals))] = 1.0
            E_quad = np.zeros((256, len(vals)), np.float32)
        E_lin_list.append(E_lin)
        E_quad_list.append(E_quad)

    # Construct Z: concatenate linear then quadratic encodings
    Z_lin = np.concatenate([E[X[:, j]] for j, E in enumerate(E_lin_list)], axis=1)
    Z_quad = np.concatenate([E[X[:, j]] for j, E in enumerate(E_quad_list)], axis=1)
    Z = np.concatenate([Z_lin, Z_quad], axis=1).astype(np.float32)
    n, k = Z.shape  # k = 2*d (since all ordinal)

    # Linear model (logistic regression) on Z
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Split weights: first d for linear, next d for quadratic
    W_lin = W1[:d]   # (d, C)
    W_quad = W1[d:]  # (d, C)

    # Precompute tables
    T_lin = np.stack([E_lin_list[j] @ W_lin[j:j+1] for j in range(d)], axis=0)  # (d, 256, C)
    T_quad = np.stack([E_quad_list[j] @ W_quad[j:j+1] for j in range(d)], axis=0)  # (d, 256, C)

    # Flatten to float32 little-endian
    out = struct.pack("<3i", MAGIC, d, C)
    out += T_lin.astype("<f4").tobytes()
    out += T_quad.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-poly2: per-pixel quadratic linear model. ./infer weights.bin in.rec N */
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
    if (nw < 12 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected_floats = 2L * d * 256 * C + C;
    if (nw != 12 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T_lin = (const float *)(hd + 3);
    const float *T_quad = T_lin + (long)d * 256 * C;
    const float *b1 = T_quad + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *tl = T_lin + ((long)j * 256 + xi[j]) * C;
            const float *tq = T_quad + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) {
                acc[c] += tl[c] + tq[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```