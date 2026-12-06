```hypothesis
Family: label-additive (per-feature lookup tables with linear aggregation).
Why: Optdigits pixels are ordinal 0..16; a linear model forces monotonic effects, but digit shapes have non-monotonic pixel importance. A per-pixel lookup table (64×17×10 ≈ 11k params) captures arbitrary univariate relationships while staying extremely fast at inference (640 adds/item). It should beat linear (0.9613) and approach mlp16 (0.9770) at near-linear cost.
Failure: If dev accuracy ≤ 0.962 or instructions/item > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-additive: per-feature lookup tables for ordinal bytes, trained with Adam.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format: magic 0x41444449, int32 d, V, C; float32 table[d][V][C]; float32 bias[C]."""
import json, math, struct, sys

import numpy as np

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
    d, C = X.shape[1], card["classes"]
    V = int(X.max()) + 1          # 17 for optdigits (0..16)
    rng = np.random.default_rng(SEED)

    # parameters: table[d, V, C], bias[C]
    table = np.zeros((d, V, C), dtype=np.float32)
    bias = np.zeros(C, dtype=np.float32)
    params = [table, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward: scores = bias + sum_j table[j, xb[:,j], :]
            scores = bias.astype(np.float32)  # (C,)
            for j in range(d):
                scores += table[j, xb[:, j], :].sum(axis=0)   # (C,)

            # softmax + cross-entropy gradient
            scores -= scores.max()
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum()
            probs[np.arange(bsz), yb] -= 1.0
            grad_scores = (probs / bsz).astype(np.float32)   # (bsz, C)

            # gradients
            grad_table = np.zeros_like(table)
            grad_bias = grad_scores.sum(axis=0)
            for j in range(d):
                # accumulate gradient for each feature value
                np.add.at(grad_table[j], xb[:, j], grad_scores)

            # L2 regularization
            grad_table += L2 * table
            grad_bias += L2 * bias

            grads = [grad_table, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x41444449  # "ADDI"
    hdr = struct.pack("<4i", magic, d, V, C)
    body = table.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-additive inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..V-1). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x41444449) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], C = hd[3];
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * V * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *table = (const float *)(hd + 4);
    const float *bias = table + (long)d * V * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *row = table + ((long)j * V + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```