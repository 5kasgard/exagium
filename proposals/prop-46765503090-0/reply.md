```hypothesis
Family: label-gam (Generalized Additive Model with per-feature per-class lookup tables).
Why: Optdigits pixels are ordinal 0..16; linear z-scoring forces affine per-pixel effects, but ink intensity likely has non-monotonic class relevance (e.g., both mid and high values signal strokes). A GAM learns an arbitrary 17-entry table per pixel per class, capturing such nonlinearities with same O(d·C) inference adds as linear (640 adds/item), and 43 KB weights fit in L1 cache.
Failure mode: If per-pixel effects are truly linear or interactions dominate (GAM assumes additivity), accuracy matches label-linear at higher memory cost.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.03, 1e-3, 64, 600000, 100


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
    d = X.shape[1]
    V = int(X.max()) + 1

    rng = np.random.default_rng(SEED)
    tables = rng.normal(0, 0.01, (d, V, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    m_tables = np.zeros_like(tables)
    v_tables = np.zeros_like(tables)
    m_bias = np.zeros_like(bias)
    v_bias = np.zeros_like(bias)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    y_onehot = np.eye(C, dtype=np.float32)[y]

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y_onehot[idx]
            B = xb.shape[0]

            scores = bias[None, :].copy()
            for j in range(d):
                scores += tables[j, xb[:, j], :]

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            grad_scores = (probs - yb) / B

            grad_bias = grad_scores.sum(axis=0) + L2 * bias

            grad_tables = np.zeros_like(tables)
            for j in range(d):
                np.add.at(grad_tables[j], xb[:, j], grad_scores)
            grad_tables += L2 * tables

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * grad_bias * grad_bias
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)

            m_tables = beta1 * m_tables + (1 - beta1) * grad_tables
            v_tables = beta2 * v_tables + (1 - beta2) * grad_tables * grad_tables
            tables -= LR * (m_tables / (1 - beta1 ** t)) / (np.sqrt(v_tables / (1 - beta2 ** t)) + eps)

    out = struct.pack("<4i", 0x47414D31, d, C, V)
    out += bias.astype("<f4").tobytes()
    out += tables.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || V < 1 || V > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)C * 4 + (long)d * V * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *bias = (float *)(hd + 4);
    float *tables = bias + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            if (v >= V) v = V - 1;
            const float *tab = tables + ((long)j * V + v) * C;
            for (int c = 0; c < C; c++) scores[c] += tab[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```