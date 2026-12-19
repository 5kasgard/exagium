```hypothesis
Family: label-diff (linear on raw + first/second differences).
Why: Anomalies are spikes, level shifts, or frequency changes in sinusoids; these manifest as large local derivatives or curvature. A linear model on z-scored raw values, first differences, and second differences captures these temporal signatures with only 189 features. It should beat label-linear (raw-only) on dev accuracy while adding ~189 table lookups per item (still sub-microsecond).
Failure sign: Dev accuracy <= label-linear, or inference cost >2x label-linear.
```

```python
"""label-diff: Linear anomaly detector on raw, first-diff, second-diff features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports binary weights: magic 0x44494646, n_raw, n_diff, n_diff2, C;
float32 tables [n_raw*256 + n_diff*511 + n_diff2*1021], then bias_diff."""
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
    C = card["classes"]
    assert C == 2, "binary only"
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Raw features (64 positions, values 0..255)
    raw_mu = X.mean(axis=0, dtype=np.float64)
    raw_sd = X.std(axis=0, dtype=np.float64)
    raw_sd[raw_sd == 0] = 1.0
    Z_raw = (X.astype(np.float64) - raw_mu) / raw_sd

    # First differences (63 positions, values -255..255)
    X_diff = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)
    diff_mu = X_diff.mean(axis=0, dtype=np.float64)
    diff_sd = X_diff.std(axis=0, dtype=np.float64)
    diff_sd[diff_sd == 0] = 1.0
    Z_diff = (X_diff.astype(np.float64) - diff_mu) / diff_sd

    # Second differences (62 positions, values -510..510)
    X_diff2 = X_diff[:, 1:] - X_diff[:, :-1]
    diff2_mu = X_diff2.mean(axis=0, dtype=np.float64)
    diff2_sd = X_diff2.std(axis=0, dtype=np.float64)
    diff2_sd[diff2_sd == 0] = 1.0
    Z_diff2 = (X_diff2.astype(np.float64) - diff2_mu) / diff2_sd

    # Concatenate all features
    Z = np.concatenate([Z_raw, Z_diff, Z_diff2], axis=1).astype(np.float32)
    n, k = Z.shape
    assert k == 64 + 63 + 62

    # Binary logistic regression: learn W_diff (k,) and b_diff (scalar)
    W = np.zeros(k, np.float32)
    b = np.float32(0.0)
    m, v = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0

    def sigmoid_grad(scores, yy):
        # scores: (batch,), yy: (batch,) in {0,1}
        p = 1.0 / (1.0 + np.exp(-scores))
        grad = p - yy.astype(np.float32)
        return grad  # dL/ds

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = sigmoid_grad(scores, yy)  # (batch,)
            # gradients
            gr_W = (z.T @ g) / len(yy) + L2 * W
            gr_b = g.mean()
            t += 1
            # Adam update
            m = 0.9 * m + 0.1 * gr_W
            v = 0.999 * v + 0.001 * gr_W * gr_W
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            mb = 0.9 * mb + 0.1 * gr_b
            vb = 0.999 * vb + 0.001 * gr_b * gr_b
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Build lookup tables: for each feature, table[value] = W[f] * (value - mu[f]) / sd[f]
    # Raw: 64 features, 256 values (0..255)
    raw_table = np.empty((64, 256), np.float32)
    for j in range(64):
        vals = np.arange(256, dtype=np.float32)
        raw_table[j] = W[j] * (vals - raw_mu[j]) / raw_sd[j]

    # Diff: 63 features, 511 values (-255..255)
    diff_table = np.empty((63, 511), np.float32)
    for j in range(63):
        vals = np.arange(-255, 256, dtype=np.float32)
        diff_table[j] = W[64 + j] * (vals - diff_mu[j]) / diff_sd[j]

    # Diff2: 62 features, 1021 values (-510..510)
    diff2_table = np.empty((62, 1021), np.float32)
    for j in range(62):
        vals = np.arange(-510, 511, dtype=np.float32)
        diff2_table[j] = W[127 + j] * (vals - diff2_mu[j]) / diff2_sd[j]

    # Flatten tables in order: raw, diff, diff2
    tables = np.concatenate([
        raw_table.ravel(),
        diff_table.ravel(),
        diff2_table.ravel()
    ]).astype('<f4')

    bias_diff = np.float32(b)  # already logit difference

    # Write weights.bin
    magic = 0x44494646  # 'DIFF'
    n_raw, n_diff, n_diff2 = 64, 63, 62
    out = struct.pack('<5i', magic, n_raw, n_diff, n_diff2, C)
    out += tables.tobytes()
    out += struct.pack('<f', bias_diff)
    open(sys.argv[4], 'wb').write(out)


if __name__ == '__main__':
    main()
```

```c
/* label-diff infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1 byte per record (class 0 or 1).
 * Weights: magic 0x44494646, n_raw, n_diff, n_diff2, C(=2);
 * float32 tables [n_raw*256 + n_diff*511 + n_diff2*1021], then bias_diff. */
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
    if (nw < 20 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_raw = hd[1], n_diff = hd[2], n_diff2 = hd[3], C = hd[4];
    if (C != 2 || n_raw != 64 || n_diff != 63 || n_diff2 != 62) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t table_floats = (size_t)n_raw * 256 + (size_t)n_diff * 511 + (size_t)n_diff2 * 1021;
    if (nw != 20 + 4L * table_floats + 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *tables = (const float *)(hd + 5);
    const float bias_diff = *(const float *)((const char *)tables + 4 * table_floats);
    const float *raw_table = tables;
    const float *diff_table = tables + (size_t)n_raw * 256;
    const float *diff2_table = diff_table + (size_t)n_diff * 511;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float score = bias_diff;

        // Raw features (0..255)
        for (int j = 0; j < 64; j++) {
            score += raw_table[j * 256 + xi[j]];
        }

        // First differences (-255..255)
        for (int j = 0; j < 63; j++) {
            int d = (int)xi[j + 1] - (int)xi[j];
            score += diff_table[j * 511 + (d + 255)];
        }

        // Second differences (-510..510)
        for (int j = 0; j < 62; j++) {
            int d1 = (int)xi[j + 1] - (int)xi[j];
            int d2 = (int)xi[j + 2] - (int)xi[j + 1];
            int dd = d2 - d1;
            score += diff2_table[j * 1021 + (dd + 510)];
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```