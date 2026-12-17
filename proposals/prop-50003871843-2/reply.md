```hypothesis
Family: label-dftlin (DFT-based linear model). The anomaly windows are noisy sinusoids; DFT features capture frequency content directly, making anomalies (spikes, level shifts, frequency changes) more linearly separable than raw bytes. A small set of 8 frequencies (16 features) plus a linear classifier should improve accuracy over label-linear with similar inference cost (1MB lookup table, 64*16 FMA per item). Failure: if dev accuracy <= label-linear baseline.
```

```python
"""DFT-linear family for anomaly detection: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Computes 8 DFT frequencies (16 features) via per-byte lookup tables,
then trains logistic regression with Adam. Exports: magic 0x4446544C, d, K, C; float32 table[d][256][2K], w[2K], b."""
import json, math, struct, sys

import numpy as np

K = 8                 # number of DFT frequencies (1..K)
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Precompute DFT basis for frequencies 1..K
    j = np.arange(d, dtype=np.float64)
    cos_basis = np.zeros((K, d), dtype=np.float64)
    sin_basis = np.zeros((K, d), dtype=np.float64)
    for f in range(1, K + 1):
        cos_basis[f - 1] = np.cos(2 * np.pi * f * j / d)
        sin_basis[f - 1] = np.sin(2 * np.pi * f * j / d)

    # Inverse quantization: byte -> float in [-4, 4]
    byte_val = (np.arange(256, dtype=np.float64) / 255.0) * 8.0 - 4.0

    # Lookup table: [d, 256, 2*K] float32
    table = np.zeros((d, 256, 2 * K), dtype=np.float32)
    for pos in range(d):
        for v in range(256):
            x = byte_val[v]
            for f_idx in range(K):
                table[pos, v, 2 * f_idx] = x * cos_basis[f_idx, pos]
                table[pos, v, 2 * f_idx + 1] = x * sin_basis[f_idx, pos]

    # Compute features for all training windows
    Z = np.zeros((n, 2 * K), dtype=np.float32)
    for i in range(n):
        for pos in range(d):
            Z[i] += table[pos, X[i, pos]]

    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, size=2 * K).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yy).astype(np.float32)
            gw = (z.T @ grad) / len(yy) + L2 * w
            gb = grad.mean()
            t += 1
            # Adam update
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            m_b = 0.9 * m_b + 0.1 * gb
            v_b = 0.999 * v_b + 0.001 * gb * gb
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (m_b / (1 - 0.9 ** t)) / (np.sqrt(v_b / (1 - 0.999 ** t)) + 1e-8)

    # Export weights.bin
    magic = 0x4446544C  # 'DFTL'
    header = struct.pack("<4i", magic, d, K, C)
    table_bytes = table.astype("<f4").tobytes()
    w_bytes = w.astype("<f4").tobytes()
    b_bytes = np.array([b], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(header + table_bytes + w_bytes + b_bytes)


if __name__ == "__main__":
    main()
```

```c
/* DFT-linear inference for anomaly detection: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x4446544C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 8 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    int F = 2 * K;  // 16 features
    long expected = 16L + 4L * ((long)d * 256 * F + F + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *table = (const float *)(hd + 4);
    const float *w = table + (long)d * 256 * F;
    const float *b = w + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(feat, 0, sizeof(float) * F);
        for (int j = 0; j < d; j++) {
            const float *t = table + ((long)j * 256 + xi[j]) * F;
            for (int f = 0; f < F; f++) feat[f] += t[f];
        }
        float score = b[0];
        for (int f = 0; f < F; f++) score += feat[f] * w[f];
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```