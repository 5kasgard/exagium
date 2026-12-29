```hypothesis
Family: label-diff-linear. A linear model on per-position z-scored bytes plus their first and second differences. Anomalies (spikes, level shifts, frequency changes) produce sharp signatures in derivatives, which a linear model on raw bytes alone may miss. If dev accuracy does not exceed label-linear, it suggests the anomalies are already linearly separable in the raw byte space or that the derivative features add noise without signal.
```

```python
"""label-diff-linear: linear model on bytes + first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports lookup tables for original bytes (256 values), first differences (511 values),
and second differences (1021 values) per position, plus biases."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4C464944  # "DIFL" little-endian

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
    n, d = X.shape
    assert d == 64

    # Compute features: original, first diff, second diff
    Xf = X.astype(np.float32)
    diff1 = Xf[:, 1:] - Xf[:, :-1]           # (n, 63)
    diff2 = diff1[:, 1:] - diff1[:, :-1]     # (n, 62)

    # Standardize per feature
    orig_mean = Xf.mean(axis=0)
    orig_std  = Xf.std(axis=0) + 1e-8
    d1_mean   = diff1.mean(axis=0)
    d1_std    = diff1.std(axis=0) + 1e-8
    d2_mean   = diff2.mean(axis=0)
    d2_std    = diff2.std(axis=0) + 1e-8

    Z_orig = (Xf - orig_mean) / orig_std
    Z_d1   = (diff1 - d1_mean) / d1_std
    Z_d2   = (diff2 - d2_mean) / d2_std
    Z = np.concatenate([Z_orig, Z_d1, Z_d2], axis=1).astype(np.float32)  # (n, 189)
    k = Z.shape[1]

    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables
    # Original: 64 positions * 256 values * C
    T_orig = np.zeros((d, 256, C), np.float32)
    for j in range(d):
        vals = np.arange(256, dtype=np.float32)
        feat = (vals - orig_mean[j]) / orig_std[j]
        T_orig[j] = feat[:, None] * W[j, :]  # (256, C)

    # First diff: 63 positions * 511 values * C  (range -255..255)
    T_d1 = np.zeros((63, 511, C), np.float32)
    for j in range(63):
        vals = np.arange(-255, 256, dtype=np.float32)
        feat = (vals - d1_mean[j]) / d1_std[j]
        T_d1[j] = feat[:, None] * W[d + j, :]

    # Second diff: 62 positions * 1021 values * C (range -510..510)
    T_d2 = np.zeros((62, 1021, C), np.float32)
    for j in range(62):
        vals = np.arange(-510, 511, dtype=np.float32)
        feat = (vals - d2_mean[j]) / d2_std[j]
        T_d2[j] = feat[:, None] * W[d + 63 + j, :]

    # Write weights.bin
    # Header: magic, d_orig, d_d1, d_d2, C
    header = struct.pack("<5i", MAGIC, d, 63, 62, C)
    out = header
    out += b.astype("<f4").tobytes()
    out += T_orig.astype("<f4").tobytes()
    out += T_d1.astype("<f4").tobytes()
    out += T_d2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C464944) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_orig = hd[1], d_d1 = hd[2], d_d2 = hd[3], C = hd[4];
    if (d_orig != 64 || d_d1 != 63 || d_d2 != 62 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    /* Expected weight size:
     * header 20 bytes + biases C*4 + T_orig[d_orig*256*C]*4 + T_d1[d_d1*511*C]*4 + T_d2[d_d2*1021*C]*4 */
    long expected = 20L + (long)C*4
        + (long)d_orig*256*C*4
        + (long)d_d1*511*C*4
        + (long)d_d2*1021*C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *bias = p; p += C;
    const float *T_orig = p; p += (long)d_orig * 256 * C;
    const float *T_d1   = p; p += (long)d_d1 * 511 * C;
    const float *T_d2   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[2];
    int diff1[63], diff2[62];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        logits[0] = bias[0]; logits[1] = bias[1];

        /* original bytes */
        for (int j = 0; j < 64; j++) {
            const float *t = T_orig + ((long)j * 256 + xi[j]) * C;
            logits[0] += t[0]; logits[1] += t[1];
        }

        /* first differences */
        for (int j = 0; j < 63; j++) {
            int d = (int)xi[j+1] - (int)xi[j];          // range -255..255
            diff1[j] = d;
            const float *t = T_d1 + ((long)j * 511 + (d + 255)) * C;
            logits[0] += t[0]; logits[1] += t[1];
        }

        /* second differences */
        for (int j = 0; j < 62; j++) {
            int d = diff1[j+1] - diff1[j];              // range -510..510
            const float *t = T_d2 + ((long)j * 1021 + (d + 510)) * C;
            logits[0] += t[0]; logits[1] += t[1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```