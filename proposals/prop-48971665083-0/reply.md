```hypothesis
Family: label-polyadj (linear on pixels + adjacent products). Optdigits are 8x8 images; adjacent pixel products capture local edge/corner structure. Adds 112 features to 64 pixels. Linear training (Adam) stays fast; inference adds 112 multiplications. Target: >0.9613 accuracy (label-linear) at <2x its inference cost. Failure if dev accuracy <= 0.9613 or cost > label-mlp16.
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

def expand(X):
    n = X.shape[0]
    out = np.zeros((n, 176), dtype=np.float32)
    out[:, :64] = X.astype(np.float32)
    col = 64
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c < 7:
                out[:, col] = X[:, idx].astype(np.float32) * X[:, idx + 1].astype(np.float32)
                col += 1
            if r < 7:
                out[:, col] = X[:, idx].astype(np.float32) * X[:, idx + 8].astype(np.float32)
                col += 1
    assert col == 176
    return out

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    Z = expand(X)
    k = Z.shape[1]
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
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

    out = struct.pack("<3i", 0x594C4F50, k, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static const uint8_t pair_i[112] = {
    0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,
    8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,
    16,16,17,17,18,18,19,19,20,20,21,21,22,22,23,
    24,24,25,25,26,26,27,27,28,28,29,29,30,30,31,
    32,32,33,33,34,34,35,35,36,36,37,37,38,38,39,
    40,40,41,41,42,42,43,43,44,44,45,45,46,46,47,
    48,48,49,49,50,50,51,51,52,52,53,53,54,54,55,
    56,57,58,59,60,61,62
};
static const uint8_t pair_j[112] = {
    1,8,2,9,3,10,4,11,5,12,6,13,7,14,15,
    9,16,10,17,11,18,12,19,13,20,14,21,15,22,23,
    17,24,18,25,19,26,20,27,21,28,22,29,23,30,31,
    25,32,26,33,27,34,28,35,29,36,30,37,31,38,39,
    33,40,34,41,35,42,36,43,37,44,38