```hypothesis
Anomalies (spikes, level shifts, frequency changes) create sharp temporal discontinuities invisible to per-position linear models. Adding first/second differences as features captures these with only integer subtractions and small lookup tables at inference. A linear model on bytes + diff1 (63×64 bins) + diff2 (62×64 bins) should beat label-linear by >1% accuracy. If dev gain is ≤0.5%, temporal structure isn't linearly separable in difference space.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # 'TEM1'
DB1, DB2 = 64, 64  # diff quantization bins


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quantize_diff1(x):
    # x in [-255, 255] -> bin in [0, 63]
    return np.clip((x + 256) // 8, 0, DB1 - 1)


def quantize_diff2(x):
    # x in [-510, 510] -> bin in [0, 63]
    return np.clip((x + 512) // 16, 0, DB2 - 1)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Compute difference features
    X1 = X_bytes[:, 1:].astype(np.int16) - X_bytes[:, :-1].astype(np.int16)          # (n, 63)
    X2 = X_bytes[:, 2:].astype(np.int16) - 2 * X_bytes[:, 1:-1].astype(np.int16) + X_bytes[:, :-2].astype(np.int16)  # (n, 62)
    Q1 = quantize_diff1(X1)  # (n, 63)
    Q2 = quantize_diff2(X2)  # (n, 62)

    rng = np.random.default_rng(SEED)

    # Build per-feature lookup tables (z-scored ordinal encoding)
    # Original bytes: 64 positions × 256 values
    # Diff1: 63 positions × 64 bins
    # Diff2: 62 positions × 64 bins
    enc_tables = []  # list of (num_positions, num_values, table_float64[num_values, C])
    # Original bytes
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        table = ((np.arange(256) - mu) / sd)[:, None]  # (256, 1)
        enc_tables.append((1, 256, table))
    # Diff1
    for j in range(d - 1):
        v = Q1[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        table = ((np.arange(DB1) - mu) / sd)[:, None]
        enc_tables.append((1, DB1, table))
    # Diff2
    for j in range(d - 2):
        v = Q2[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        table = ((np.arange(DB2) - mu) / sd)[:, None]
        enc_tables.append((1, DB2, table))

    # Total feature dimension after one-hot (but we use lookup tables directly in inference)
    # For training, we construct design matrix Z: n × total_weights
    total_w = sum(t[1] for t in enc_tables)  # 64*256 + 63*64 + 62*64 = 16384 + 4032 + 3968 = 24384
    Z = np.zeros((n, total_w), dtype=np.float32)
    col = 0
    for pos, num_vals, _ in enc_tables:
        if pos == 1:
            # Original bytes
            idx = X_bytes[:, len(enc_tables) - len([e for e in enc_tables if e[1]==256]) + (col // 256)]  # hacky, redo cleaner
            pass
    # Let's do it cleanly:
    Z = np.zeros((n, total_w), dtype=np.float32)
    col = 0
    # Original bytes
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        Z[:, col + X_bytes[:, j]] = (X_bytes[:, j] - mu) / sd
        col += 256
    # Diff1
    for j in range(d - 1):
        v = Q1[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        Z[:, col + Q1[:, j]] = (Q1[:, j] - mu) / sd
        col += DB1
    # Diff2
    for j in range(d - 2):
        v = Q2[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        Z[:, col + Q2[:, j]] = (Q2[:, j] - mu) / sd
        col += DB2
    assert col == total_w

    k = total_w
    # Linear model (H=0): W1[k, C], b1[C]
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W1 + b1
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights: magic, d, d1, d2, C, H=0; then tables T0, T1, T2, b1
    # T0: d × 256 × C, T1: (d-1) × DB1 × C, T2: (d-2) × DB2 × C
    T0 = np.zeros((d, 256, C), np.float32)
    T1 = np.zeros((d - 1, DB1, C), np.float32)
    T2 = np.zeros((d - 2, DB2, C), np.float32)

    col = 0
    for j in range(d):
        T0[j, :, :] = W1[col:col + 256, :]
        col += 256
    for j in range(d - 1):
        T1[j, :, :] = W1[col:col + DB1, :]
        col += DB1
    for j in range(d - 2):
        T2[j, :, :] = W1[col:col + DB2, :]
        col += DB2

    out = struct.pack("<6i", MAGIC, d, d - 1, d - 2, C, 0)
    out += T0.astype("<f4").tobytes()
    out += T1.astype("<f4").tobytes()
    out += T2.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], d1 = hd[2], d2 = hd[3], C = hd[4], H = hd[5];
    if (C != 2 || H != 0 || d != 64 || d1 != 63 || d2 != 62) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const int DB1 = 64, DB2 = 64;
    long expected = 24L + 4L * ((long)d * 256 * C + (long)d1 * DB1 * C + (long)d2 * DB2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T0 = (const float *)(hd + 6);
    const float *T1 = T0 + (long)d * 256 * C;
    const float *T2 = T1 + (long)d1 * DB1 * C;
    const float *b1 = T2 + (long)d2 * DB2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = b1[0]; scores[1] = b1[1];

        // Original bytes
        for (int j = 0; j < d; j++) {
            const float *t = T0 + ((long)j * 256 + xi[j]) * C;
            scores[0] += t[0]; scores[1] += t[1];
        }
        // First differences
        for (int j = 0; j < d1; j++) {
            int diff = xi[j + 1] - xi[j];
            int bin = (diff + 256) >> 3; if (bin < 0) bin = 0; else if (bin >= DB1) bin = DB1 - 1;
            const float *t = T1 + ((long)j * DB1 + bin) * C;
            scores[0] += t[0]; scores[1] += t[1];
        }
        // Second differences
        for (int j = 0; j < d2; j++) {
            int diff2 = xi[j + 2] - 2 * xi[j + 1] + xi[j];
            int bin = (diff2 + 512) >> 4; if (bin < 0) bin = 0; else if (bin >= DB2) bin = DB2 - 1;
            const float *t = T2 + ((long)j * DB2 + bin) * C;
            scores[0] += t[0]; scores[1] += t[1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```