```hypothesis
Family: label-fm (Factorization Machine with rank-8 pairwise interactions).
Why: Adult income has known feature interactions (e.g., education × occupation) that linear models miss. FM captures all pairwise interactions with O(d·k) parameters (k=8), adding little inference cost over linear. It should beat label-linear's 0.8524 accuracy while staying far cheaper than GBDT.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% (absolute) the interaction modeling is not pulling its weight.
```

```python
"""Factorization Machine for tabular label tasks (fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored scalar; categorical -> one-hot over training categories (255=unseen->zeros).
FM: logit = w0 + sum_i w_i x_i + 0.5 * sum_f ((sum_i v_{i,f} x_i)^2 - sum_i v_{i,f}^2 x_i^2).
Exported as per-byte lookup tables: int32 magic 0x464D31, d, F, C; float32 w0; float32 linear[d*256]; float32 factor[d*256*F]."""
import json, math, struct, sys

import numpy as np

F = 8                 # factor dimension
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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

    # Build per-feature encoding matrices E_j: (256, dim_j)
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j]
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
            dims.append(1)
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            dims.append(len(vals))
        enc.append(E)

    # Concatenate to design matrix Z (n, k)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1)
    n, k = Z.shape

    # FM parameters
    w0 = np.float32(0.0)
    w = np.zeros(k, np.float32)
    V = (rng.uniform(-1, 1, (k, F)) * math.sqrt(6.0 / k)).astype(np.float32)
    params = [w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)

            # FM forward
            linear = z @ w
            vx = z @ V                      # (m, F)
            vx2 = (z * z) @ (V * V)         # (m, F)
            inter = 0.5 * np.sum(vx * vx - vx2, axis=1)
            logit = w0 + linear + inter
            p = sigmoid(logit)
            p[np.arange(m), yy] -= 1.0
            grad_logit = (p / m).astype(np.float32)   # (m,)

            # Gradients
            grad_w = z.T @ grad_logit + L2 * w
            grad_V = np.zeros_like(V)
            for f in range(F):
                vxf = vx[:, f]
                grad_V[:, f] = z.T @ (grad_logit * (vxf - V[:, f] * z * z)) + L2 * V[:, f]

            grads = [grad_w, grad_V]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)

    # Build per-byte lookup tables
    # linear_table[d, 256], factor_table[d, 256, F]
    linear_table = np.zeros((d, 256), np.float32)
    factor_table = np.zeros((d, 256, F), np.float32)
    off = 0
    for j in range(d):
        dim = dims[j]
        Ej = enc[j]
        wj = w[off:off + dim]
        Vj = V[off:off + dim]
        linear_table[j] = Ej @ wj
        for f in range(F):
            factor_table[j, :, f] = Ej @ Vj[:, f]
        off += dim

    # Pack weights
    magic = 0x464D31  # 'FM1'
    header = struct.pack("<4i", magic, d, F, C)
    body = (
        np.array([w0], dtype="<f4").tobytes() +
        linear_table.astype("<f4").tobytes() +
        factor_table.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1).
 * Weights format: int32 magic(0x464D31), d, F, C; float32 w0; float32 linear[d*256]; float32 factor[d*256*F]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (C != 2 || F < 1 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 * (1L + F);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *w0 = (const float *)(hd + 4);
    const float *linear = w0 + 1;
    const float *factor = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = *w0;
        for (int j = 0; j < d; j++) {
            logit += linear[(long)j * 256 + xi[j]];
        }
        for (int f = 0; f < F; f++) {
            float sum_vxf = 0.0f, sum_vx2f = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = factor[((long)j * 256 + xi[j]) * F + f];
                sum_vxf += v;
                sum_vx2f += v * v;
            }
            logit += 0.5f * (sum_vxf * sum_vxf - sum_vx2f);
        }
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```