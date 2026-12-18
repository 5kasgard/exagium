```hypothesis
Family: label-diff-linear (linear model on raw bytes and first differences).
Why: Anomalies (spikes, level shifts, frequency changes) create sharp local deviations in the first difference of the sinusoid. A linear model on differences adds only ~3× the features of label-linear but captures these transient patterns effectively. Inference remains a simple table lookup with minimal overhead.
Failure signal: If dev accuracy does not exceed label-linear by >0.5% or inference cost per item more than doubles, the family does not justify its complexity.
```

```python
"""label-diff-linear: linear model on raw bytes and first differences for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4449464C, d, H=0, C, diff_values=511;
float32 T_raw[d][256][C], T_diff[d][511][C], b1[C]."""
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
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_raw.shape[1]
    assert d == 64

    # Compute first differences (0 for first sample)
    X_diff = np.zeros_like(X_raw, dtype=np.int16)
    X_diff[:, 1:] = X_raw[:, 1:].astype(np.int16) - X_raw[:, :-1].astype(np.int16)
    # Map to 0..510
    X_diff_mapped = X_diff + 255

    rng = np.random.default_rng(SEED)

    # Per-position statistics for raw and diff
    mean_raw = X_raw.mean(axis=0).astype(np.float64)
    std_raw = X_raw.std(axis=0).astype(np.float64)
    std_raw[std_raw == 0] = 1.0
    mean_diff = X_diff_mapped.mean(axis=0).astype(np.float64)
    std_diff = X_diff_mapped.std(axis=0).astype(np.float64)
    std_diff[std_diff == 0] = 1.0

    # Encoding matrices: (d, vocab, 1) because each position contributes one feature
    E_raw = np.zeros((d, 256), dtype=np.float64)
    for j in range(d):
        E_raw[j] = (np.arange(256) - mean_raw[j]) / std_raw[j]
    E_diff = np.zeros((d, 511), dtype=np.float64)
    for j in range(d):
        E_diff[j] = (np.arange(511) - mean_diff[j]) / std_diff[j]

    # Build design matrix Z (n, 2*d)
    n = X_raw.shape[0]
    Z = np.empty((n, 2 * d), dtype=np.float32)
    for j in range(d):
        Z[:, j] = E_raw[j, X_raw[:, j]]
        Z[:, d + j] = E_diff[j, X_diff_mapped[:, j]]

    k = Z.shape[1]  # 128
    # Initialize weights and bias
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W1 + b1, yy)
            grad_W1 = z.T @ g + L2 * W1
            grad_b1 = g.sum(axis=0)
            grads = [grad_W1, grad_b1]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables
    T_raw = np.zeros((d, 256, C), dtype=np.float32)
    T_diff = np.zeros((d, 511, C), dtype=np.float32)
    for j in range(d):
        T_raw[j] = (E_raw[j][:, None] * W1[j, :]).astype(np.float32)
        T_diff[j] = (E_diff[j][:, None] * W1[d + j, :]).astype(np.float32)

    # Write weights file
    magic = 0x4449464C  # 'DIFL'
    diff_values = 511
    header = struct.pack("<5i", magic, d, 0, C, diff_values)
    out = header
    out += T_raw.astype("<f4").tobytes()
    out += T_diff.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], diff_values = hd[4];
    if (d != 64 || H != 0 || C != 2 || diff_values != 511) {
        fprintf(stderr, "bad weights header: d=%d H=%d C=%d diff_values=%d\n", d, H, C, diff_values); return 3;
    }
    long total_floats = (long)d * 256 * C + (long)d * diff_values * C + C;
    if (nw != 20 + total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *data = (const float *)(hd + 5);
    const float *T_raw = data;
    const float *T_diff = T_raw + (long)d * 256 * C;
    const float *b1 = T_diff + (long)d * diff_values * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = b1[0]; scores[1] = b1[1];
        int prev = 0;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            int diff = (j == 0) ? 0 : (v - prev);
            prev = v;
            int diff_idx = diff + 255; // 0..510
            const float *tr = T_raw + ((long)j * 256 + v) * C;
            const float *td = T_diff + ((long)j * diff_values + diff_idx) * C;
            scores[0] += tr[0] + td[0];
            scores[1] += tr[1] + td[1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```