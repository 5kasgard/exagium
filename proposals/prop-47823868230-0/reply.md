```hypothesis
Family: label-gam (Generalized Additive Model with per-pixel lookup tables).
Why: Optdigits pixels are ordinal 0–16; a linear per-pixel effect (label-linear) assumes monotonicity, but digit strokes have non-monotonic pixel responses (e.g., both 0 and 16 can mean background). A GAM learns a free 17-value lookup per pixel (64×17×10 params), capturing non-linearities while staying extremely fast: inference is 64×10 adds + argmax, ~43 KB weights.
Failure signal: If dev accuracy ≤ label-linear (0.9613), per-pixel non-linearities don't help and interactions are essential.
```
```python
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 10 and all(t == "ordinal" for t in card["input"]["types"])

    rng = np.random.default_rng(SEED)
    table = (rng.normal(0, 0.01, (d, 17, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    m_table = np.zeros_like(table)
    v_table = np.zeros_like(table)
    m_bias = np.zeros_like(bias)
    v_bias = np.zeros_like(bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            scores = np.zeros((B, C), np.float32)
            for j in range(d):
                scores += table[j, xb[:, j], :]
            scores += bias

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = (probs / B).astype(np.float32)

            grad_table = np.zeros_like(table)
            grad_bias = grad_scores.sum(axis=0)
            for j in range(d):
                np.add.at(grad_table[j], xb[:, j], grad_scores)

            grad_table += L2 * table
            grad_bias += L2 * bias

            t += 1
            m_table = beta1 * m_table + (1 - beta1) * grad_table
            v_table = beta2 * v_table + (1 - beta2) * (grad_table * grad_table)
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (grad_bias * grad_bias)

            m_table_hat = m_table / (1 - beta1 ** t)
            v_table_hat = v_table / (1 - beta2 ** t)
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)

            table -= LR * m_table_hat / (np.sqrt(v_table_hat) + eps)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

    out = struct.pack("<3i", 0x47414D31, d, C)
    out += table.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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
    if (nw < 12 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * d * 17 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *table = (const float *)(hd + 3);
    const float *bias = table + (long)d * 17 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v <= 16) {
                const float *t = table + ((long)j * 17 + v) * C;
                for (int c = 0; c < C; c++) scores[c] += t[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```