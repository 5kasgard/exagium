```hypothesis
Hashed suffix n-gram model: each of the 16 suffixes of the context (lengths 1..16) is hashed to one of B buckets; each bucket holds a 65-d logit vector. The logits for a context are the sum of its 16 bucket vectors plus a class bias. Trained with Adam on cross-entropy. This captures variable-order n-gram statistics like Kneser-Ney but with neural generalization and fixed-size weights. Inference is 16 hash computations and 16 vector adds per item. If dev accuracy does not exceed 0.5157, the hashing collisions or lack of explicit smoothing are the limiting factors.
```
```python
import json, math, struct, sys
import numpy as np

B = 4096          # hash buckets
LR = 0.01         # Adam learning rate
L2 = 1e-5         # L2 regularization
BATCH = 64
EPOCHS = 20
SEED = 1

MAGIC = 0x484E4748  # 'HNGH'

def fnv1a_hash(bytes_obj):
    h = 0x811c9dc5
    for b in bytes_obj:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_bytes = b"".join(records(sys.argv[2]))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)

    # Precompute bucket indices for each example and each suffix length 1..d
    buckets = np.zeros((n, d), dtype=np.int32)
    for i in range(n):
        for L in range(1, d + 1):
            suffix = X[i, -L:].tobytes()
            buckets[i, L - 1] = fnv1a_hash(suffix) % B

    rng = np.random.default_rng(SEED)
    table = (rng.normal(0, 0.01, (B, C)).astype(np.float32))
    bias = np.zeros(C, dtype=np.float32)

    # Adam state
    m_table, v_table = np.zeros_like(table), np.zeros_like(table)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            logits = np.tile(bias, (bs, 1))
            for L in range(d):
                logits += table[buckets[idx, L]]

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), y[idx]] -= 1.0
            dlogits = (probs / bs).astype(np.float32)

            # Gradients
            grad_bias = dlogits.sum(axis=0) + L2 * bias
            grad_table = np.zeros_like(table)
            for L in range(d):
                np.add.at(grad_table, buckets[idx, L], dlogits)
            grad_table += L2 * table

            # Adam update
            t += 1
            for param, grad, m, v in [
                (bias, grad_bias, m_bias, v_bias),
                (table, grad_table, m_table, v_table)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    out = struct.pack("<4i", MAGIC, B, C, d)
    out += table.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E4748) { fprintf(stderr, "bad weights\n"); return 3; }
    int B = hd[1], C = hd[2], d = hd[3];
    if (C != 65 || d != 16 || B <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)B * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *table = (const float *)(hd + 4);
    const float *bias = table + (long)B * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float logits[65];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(logits, bias, C * sizeof(float));
        for (int L = 1; L <= d; L++) {
            const unsigned char *suffix = xi + d - L;
            uint32_t h = fnv1a(suffix, L) % (uint32_t)B;
            const float *row = table + (long)h * C;
            for (int c = 0; c < C; c++) logits[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```