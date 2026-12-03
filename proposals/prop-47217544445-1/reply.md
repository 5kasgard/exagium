```hypothesis
Family: label-hashngram (feature-hashed n-gram linear model). It extracts all n-grams of length 1..5 from the 16-byte context, hashes each to a fixed table (size 131072) with FNV-1a, and learns a linear classifier (Adam, L2=1e-4, lr=0.01) on the hashed features. This captures high-order n-gram statistics like Kneser-Ney but with learned feature weights and no rigid backoff, allowing flexible interpolation. The large hash space reduces collisions, and the linear model trains fast on CPU. If dev accuracy does not exceed 0.5157, the hashing capacity or n-gram order is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split)
HASH_SIZE = 131072          # 2^17
MAX_ORDER = 5
CONTEXT = 16
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def fnv1a_32(data: bytes) -> int:
    h = 0x811c9dc5
    for b in data:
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

def extract_ngrams(ctx: bytes):
    """Yield (hash_index) for all n-grams of length 1..MAX_ORDER in ctx."""
    n = len(ctx)
    for start in range(n):
        for length in range(1, MAX_ORDER + 1):
            if start + length > n:
                break
            # hash length byte + n-gram bytes
            h = fnv1a_32(bytes([length]) + ctx[start:start+length])
            yield h % HASH_SIZE

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    # Load all training data
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    assert len(y_recs) == n
    # Convert to arrays
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(n, CONTEXT)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Precompute feature indices for each example (list of arrays)
    feat_indices = []
    for i in range(n):
        idxs = list(extract_ngrams(X[i].tobytes()))
        feat_indices.append(np.array(idxs, dtype=np.int32))

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(HASH_SIZE, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_size = len(idx)
            # Accumulate gradients
            gW = np.zeros_like(W)
            gb = np.zeros_like(b)
            for i in idx:
                f = feat_indices[i]
                # logits = b + sum_f W[f]
                logits = b + W[f].sum(axis=0)
                # softmax
                logits -= logits.max()
                exp_logits = np.exp(logits)
                probs = exp_logits / exp_logits.sum()
                # gradient: probs - one_hot(y[i])
                probs[y[i]] -= 1.0
                # accumulate
                gW[f] += probs.astype(np.float32)
                gb += probs.astype(np.float32)
            # Average and add L2
            gW /= batch_size
            gb /= batch_size
            gW += L2 * W
            gb += L2 * b

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, hash_size, C, max_order, context_bytes, then W (row-major float32), then b (float32)
    magic = 0x484E474C  # "HNGL"
    out = struct.pack("<5i", magic, HASH_SIZE, C, MAX_ORDER, CONTEXT)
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

static uint32_t fnv1a_32(const unsigned char *data, size_t len) {
    uint32_t h = 0x811c9dc5;
    for (size_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights\n"); return 3; }
    int hash_size = hd[1], C = hd[2], max_order = hd[3], context = hd[4];
    if (C < 1 || C > 256 || max_order < 1 || max_order > context || context != 16) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 20 + 4L * hash_size * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 5);
    const float *b = W + (long)hash_size * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    unsigned char tmp[17]; // max n-gram length + 1 for length byte

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != context) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, context); return 3; }

        // init scores with bias
        for (int c = 0; c < C; c++) scores[c] = b[c];

        // extract n-grams
        for (int start = 0; start < context; start++) {
            for (int len = 1; len <= max_order; len++) {
                if (start + len > context) break;
                tmp[0] = (unsigned char)len;
                memcpy(tmp + 1, xi + start, len);
                uint32_t h = fnv1a_32(tmp, len + 1) % (uint32_t)hash_size;
                const float *w = W + (long)h * C;
                for (int c = 0; c < C; c++) scores[c] += w[c];
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```