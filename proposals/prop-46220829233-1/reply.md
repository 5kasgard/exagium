```hypothesis
Family: label-gam (Generalized Additive Model with per-pixel lookup tables).
Why: Optdigits pixels are ordinal 0..16 but their class-conditional effects need not be monotonic (e.g., mid-range intensities may distinguish loops from strokes better than extremes). A GAM learns an arbitrary 17-bin transformation per pixel followed by a linear combiner, strictly generalizing label-linear's fixed z-score encoding while keeping identical inference structure (64 table lookups + 10-class accumulation).
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 6000 Ir/item.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-3
BATCH = 64
EPOCHS = 100
V_MAX = 16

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

    rng = np.random.default_rng(SEED)
    tables = rng.normal(0, 0.01, size=(d, V_MAX + 1, C)).astype(np.float32)
    bias = np.zeros(C, dtype=np.float32)

    m_tables = np.zeros_like(tables)
    v_tables = np.zeros_like(tables)
    m_bias = np.zeros_like(bias)
    v_bias = np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    Xc = np.clip(X, 0, V_MAX)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xc[idx]
            yb = y[idx]
            B = len(yb)

            logits = np.broadcast_to(bias, (B, C)).copy()
            for j in range(d):
                logits += tables[j, xb[:, j]]

            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            grad_bias = grad_logits.sum(axis=0)
            grad_tables = np.zeros_like(tables)
            for j in range(d):
                np.add.at(grad_tables[j], xb[:, j], grad_logits)

            grad_tables += L2 * tables
            grad_bias += L2 * bias

            t += 1
            m_tables = beta1 * m_tables + (1 - beta1) * grad_tables
            v_tables = beta2 * v_tables + (1 - beta2) * (grad_tables * grad_tables)
            tables -= LR * (m_tables / (1 - beta1 ** t)) / (np.sqrt(v_tables / (1 - beta2 ** t)) + eps)

            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (grad_bias * grad_bias)
            bias -= LR * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)

    header = struct.pack("<4i", 0x47414D31, d, C, V_MAX)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(tables.astype("<f4").tobytes())
        f.write(bias.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V_MAX = hd[3];
    if (C < 1 || C > 256 || d != 64 || V_MAX != 16) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * d * (V_MAX + 1) * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *tables = (const float *)(hd + 4);
    const float *bias = tables + (long)d * (V_MAX + 1) * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v > V_MAX) v = V_MAX;
            const float *row = tables + ((long)j * (V_MAX + 1) + v) * C;
            for (int c = 0; c < C; c++) acc[c] += row[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```