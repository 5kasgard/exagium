```hypothesis
Family: label-ngram-linear (hashed n-gram logistic regression).
Why: Anomalies are local deviations (spike, level shift, frequency change) in a 64-sample quantized sinusoid.
     Hashed n-grams (orders 1–3) capture local ordinal patterns without the 64×256 feature blow-up of label-linear.
     A fixed-size hash table (2^16) keeps inference fast (≈ 189 hash lookups + dot product per record) and memory small (256 KiB weights).
Fail signal: Dev accuracy ≤ label-linear baseline, or inference cost (instructions/item) exceeds label-linear by >20%.
```

```python
import json, math, struct, sys
import numpy as np

HASH_BITS = 16
HASH_SIZE = 1 << HASH_BITS
NGRAM_ORDERS = (1, 2, 3)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FNV_OFFSET = 0x811c9dc5
FNV_PRIME  = 0x01000193
MAGIC = 0x4E474C31  # 'NGL1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_32(buf, h=FNV_OFFSET):
    for b in buf:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h

def ngram_hashes(seq, seq_len):
    """Yield hash indices for all n-grams of orders 1..3 at each position."""
    for order in NGRAM_ORDERS:
        for pos in range(seq_len - order + 1):
            # hash = FNV1a(position_byte + ngram_bytes) mod HASH_SIZE
            h = fnv1a_32(bytes([pos]) + seq[pos:pos+order])
            yield h & (HASH_SIZE - 1)

def main():
    card = json.load(open(sys.argv[1]))
    seq_len = card["input"]["bytes"]
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Build sparse feature matrix in CSR format (indices only, values=1.0)
    indptr = np.zeros(n + 1, dtype=np.int32)
    indices_list = []
    for i, rec in enumerate(X_recs):
        indptr[i+1] = indptr[i]
        seen = set()
        for h in ngram_hashes(rec, seq_len):
            if h not in seen:
                seen.add(h)
                indices_list.append(h)
                indptr[i+1] += 1
    indices = np.array(indices_list, dtype=np.int32)

    # Model parameters
    rng = np.random.default_rng(SEED)
    W = np.zeros(HASH_SIZE, dtype=np.float32)
    b = np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            # forward
            scores = b + np.zeros(len(idx), dtype=np.float32)
            for k, i in enumerate(idx):
                start, end = indptr[i], indptr[i+1]
                scores[k] += W[indices[start:end]].sum()
            p = sigmoid(scores)
            # gradient
            grad = (p - y[idx]).astype(np.float32)
            gW = np.zeros_like(W)
            np.add.at(gW, indices[np.repeat(np.arange(len(idx)), np.diff(indptr)[idx])], grad.repeat(np.diff(indptr)[idx]))
            gW += L2 * W
            gb = grad.sum() + L2 * b
            # Adam update
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            mW_hat = mW / (1 - 0.9**t)
            vW_hat = vW / (1 - 0.999**t)
            mb_hat = mb / (1 - 0.9**t)
            vb_hat = vb / (1 - 0.999**t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<IIIII", MAGIC, HASH_SIZE, len(NGRAM_ORDERS), seq_len, 0))  # last 0 reserved
        f.write(struct.pack("<f", b))
        f.write(W.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define FNV_OFFSET 0x811c9dc5u
#define FNV_PRIME  0x01000193u
#define MAGIC      0x4E474C31u
#define HASH_BITS  16
#define HASH_SIZE  (1u << HASH_BITS)
#define HASH_MASK  (HASH_SIZE - 1)
#define NGRAM_ORDERS 3
#define MAX_ORDER 3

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a_32(const unsigned char *buf, size_t len, uint32_t h) {
    for (size_t i = 0; i < len; i++) {
        h ^= buf[i];
        h *= FNV_PRIME;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t hash_size = hd[1], ngram_orders = hd[2], seq_len = hd[3];
    if (hash_size != HASH_SIZE || ngram_orders != NGRAM_ORDERS || seq_len != 64) {
        fprintf(stderr, "weights mismatch\n"); return 3;
    }
    long expected = 20 + (long)hash_size * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float bias = *(float*)(hd + 5);
    const float *W = (const float*)(hd + 5) + 1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char tmp[MAX_ORDER + 1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != seq_len) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, seq_len); return 3; }
        float score = bias;
        for (int order = 1; order <= MAX_ORDER; order++) {
            for (int p = 0; p <= seq_len - order; p++) {
                tmp[0] = (unsigned char)p;
                memcpy(tmp + 1, xi + p, order);
                uint32_t h = fnv1a_32(tmp, order + 1, FNV_OFFSET) & HASH_MASK;
                score += W[h];
            }
        }
        float p = 1.0f / (1.0f + expf(-score));
        unsigned char label = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &label, 1);
    }
    return 0;
}
```