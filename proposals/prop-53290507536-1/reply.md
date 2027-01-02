```hypothesis
Family: label-gam (Generalized Additive Model with smooth per-feature lookup tables).
Why: The 6 ordinal features (age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week) likely have non-linear relationships with income that the linear model (label-linear, 0.8524) cannot capture. A GAM learns a separate 1D function per feature per class (256 bins × 14 features × 2 classes ≈ 7K params), regularized by second-difference smoothing on ordinal features. This adds minimal inference cost (table lookups + sum) while modeling non-linearities. The "gam" entry on the accuracy-cost front (0.8641 at 447 Ir/item) suggests this family is very competitive.
Failure signal: Dev accuracy ≤ 0.855 or inference cost > 1000 Ir/item.
```
```python
"""Generalized Additive Model for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Learns per-feature per-class lookup tables with smoothness regularization on ordinal features.
Exports: magic 0x47414D31 ('GAM1'), d, C, feature_types[d], tables[d][256][C], bias[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.1
L2_SMOOTH = 1e-3   # second-difference penalty on ordinal features
L2_WEIGHT = 1e-5   # weight decay on all tables
BATCH = 256
EPOCHS = 30
SMOOTH_START_EPOCH = 5  # apply smoothing after this many epochs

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
    types = card["input"]["types"]
    is_ordinal = np.array([t == "ordinal" for t in types], dtype=bool)

    rng = np.random.default_rng(SEED)
    # tables[feature][value][class]
    tables = np.zeros((d, 256, C), dtype=np.float32)
    bias = np.zeros(C, dtype=np.float32)

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    total_steps = EPOCHS * steps_per_epoch

    # Adam state
    m_tables = np.zeros_like(tables)
    v_tables = np.zeros_like(tables)
    m_bias = np.zeros_like(bias)
    v_bias = np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        apply_smooth = epoch >= SMOOTH_START_EPOCH
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (bs, d)
            yb = y[idx]          # (bs,)
            bs = len(yb)

            # Forward: scores[bs, C] = bias + sum_j tables[j, xb[:,j], :]
            scores = bias.astype(np.float32)  # (C,)
            for j in range(d):
                scores += tables[j, xb[:, j], :]  # (bs, C)

            # Softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (bs, C)
            probs[np.arange(bs), yb] -= 1.0
            grad = probs / bs  # (bs, C)

            # Backward: accumulate gradients for tables and bias
            g_tables = np.zeros_like(tables)
            g_bias = grad.sum(axis=0).astype(np.float32)

            for j in range(d):
                # scatter-add: for each sample, add grad[sample] to g_tables[j, xb[sample,j], :]
                np.add.at(g_tables[j], xb[:, j], grad)

            # Smoothness regularization on ordinal features (second differences)
            if apply_smooth:
                for j in range(d):
                    if is_ordinal[j]:
                        # second difference: f[v+1] - 2f[v] + f[v-1] for v=1..254
                        # gradient w.r.t f[v]: 2*(f[v] - 0.5*(f[v-1]+f[v+1])) = 2*f[v] - f[v-1] - f[v+1]
                        # We add lambda * (2*f[v] - f[v-1] - f[v+1]) to gradient
                        f = tables[j]  # (256, C)
                        # interior points v=1..254
                        g_tables[j, 1:255] += L2_SMOOTH * (2*f[1:255] - f[0:254] - f[2:256])
                        # boundary v=0: second diff uses f[0], f[1], f[2] -> 2f[0] - f[1] - f[1]? 
                        # Use one-sided: f[0] - 2f[1] + f[2] for v=1, but for v=0 penalty on f[0]-f[1]
                        # Simpler: penalize squared first diff at boundaries
                        g_tables[j, 0] += L2_SMOOTH * (f[0] - f[1])
                        g_tables[j, 255] += L2_SMOOTH * (f[255] - f[254])

            # Weight decay
            g_tables += L2_WEIGHT * tables
            g_bias += L2_WEIGHT * bias

            # Adam update
            t += 1
            m_tables = beta1 * m_tables + (1 - beta1) * g_tables
            v_tables = beta2 * v_tables + (1 - beta2) * (g_tables * g_tables)
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)

            m_tables_hat = m_tables / (1 - beta1 ** t)
            v_tables_hat = v_tables / (1 - beta2 ** t)
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)

            tables -= LR * m_tables_hat / (np.sqrt(v_tables_hat) + eps)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

    # Write weights
    # Magic, d, C, feature_types (d bytes), tables (d*256*C floats), bias (C floats)
    header = struct.pack("<3i", 0x47414D31, d, C)
    type_bytes = bytes([1 if t == "ordinal" else 0 for t in types])
    tables_bytes = tables.astype("<f4").tobytes()
    bias_bytes = bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + type_bytes + tables_bytes + bias_bytes)

if __name__ == "__main__":
    main()
```
```c
/* Generalized Additive Model inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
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
    if (nw < 12) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x47414D31) { fprintf(stderr, "bad weights: magic %08x\n", magic); return 3; }
    int d = (int)(wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24);
    int C = (int)(wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24);
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights: d=%d C=%d\n", d, C); return 3; }
    if (nw < 12L + d + (long)d * 256 * C * 4 + (long)C * 4) { fprintf(stderr, "bad weights: size mismatch\n"); return 3; }

    const unsigned char *types = wb + 12;
    const float *tables = (const float *)(wb + 12 + d);
    const float *bias = tables + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *tbl = tables + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += tbl[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```