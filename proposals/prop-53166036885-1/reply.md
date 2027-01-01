```hypothesis
Family: difflinear — linear model on per-position bytes plus first differences.  
Why: Anomalies (spikes, level shifts, frequency changes) create sharp local changes in the 64-sample sinusoid that are invisible to position-wise independent features. First differences capture these transients directly while staying linear and ultra-fast.  
Failure signal: If dev accuracy ≤ 0.988 (current best), higher-order temporal or spectral features are needed beyond pairwise differences.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # "DIFL" little-endian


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
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_f = X.astype(np.float64)
    byte_mean = X_f.mean(axis=0)
    byte_std = X_f.std(axis=0)
    byte_std[byte_std == 0] = 1.0

    diff = X_f[:, 1:] - X_f[:, :-1]          # (n, 63)
    diff_mean = diff.mean(axis=0)
    diff_std = diff.std(axis=0)
    diff_std[diff_std == 0] = 1.0

    Z = np.empty((n, 127), dtype=np.float32)
    Z[:, :64] = ((X_f - byte_mean) / byte_std).astype(np.float32)
    Z[:, 64:] = ((diff - diff_mean) / diff_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = np.zeros((127, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    T_byte = np.empty((64, 256, C), dtype=np.float32)
    for j in range(64):
        z_vals = (np.arange(256, dtype=np.float32) - byte_mean[j]) / byte_std[j]
        T_byte[j] = z_vals[:, None] * W[j, :]

    T_diff = np.empty((63, 512, C), dtype=np.float32)
    for j in range(63):
        diff_vals = (np.arange(512, dtype=np.float32) - 256 - diff_mean[j]) / diff_std[j]
        T_diff[j] = diff_vals[:, None] * W[64 + j, :]

    out = struct.pack("<4i", MAGIC, 64, 63, C)
    out += T_byte.astype("<f4").tobytes()
    out += T_diff.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_byte = hd[1], d_diff = hd[2], C = hd[3];
    if (C != 2 || d_byte != 64 || d_diff != 63) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d_byte * 256 * C + (long)d_diff * 512 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T_byte = (const float *)(hd + 4);
    const float *T_diff = T_byte + (long)d_byte * 256 * C;
    const float *bias   = T_diff + (long)d_diff * 512 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d_byte) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d_byte); return 3; }

        scores[0] = bias[0];
        scores[1] = bias[1];

        for (int j = 0; j < d_byte; j++) {
            const float *t = T_byte + ((long)j * 256 + xi[j]) * C;
            scores[0] += t[0];
            scores[1] += t[1];
        }

        for (int j = 1; j < d_byte; j++) {
            int diff = xi[j] - xi[j - 1];
            int idx = diff + 256;
            if (idx < 0) idx = 0;
            else if (idx > 511) idx = 511;
            const float *t = T_diff + ((long)(j - 1) * 512 + idx) * C;
            scores[0] += t[0];
            scores[1] += t[1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```