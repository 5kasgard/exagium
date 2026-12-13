```hypothesis
Hashed n-gram linear model (feature hashing + SGD). Character n-grams up to length 5 are hashed into a fixed-size weight table (65k entries × 65 classes). This captures high-order sequential patterns like Kneser-Ney but with a tiny, fast linear model. Beats Kneser-Ney (dev 0.5157) if accuracy >0.52 at similar or lower CPU cost; fails if accuracy ≤0.50 or cost exceeds label-gbdt.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
D = 65536            # hash table size (power of two)
MAX_ORDER = 5        # maximum n-gram length
LR = 0.1             # Adam learning rate
L2 = 1e-4            # L2 regularization
BATCH = 64           # minibatch size
EPOCHS = 20          # training epochs
SEED = 1             # deterministic seed

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_hash(bytes_seq, mask):
    h = 2166136261
    for b in bytes_seq:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h & mask

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    train_in = records(sys.argv[2])     # list of 16-byte contexts
    train_key = records(sys.argv[3])    # list of 1-byte labels

    n = len(train_in)
    X = np.frombuffer(b"".join(train_in), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in train_key], dtype=np.int64)

    # Precompute n-gram indices for every example
    mask = D - 1
    max_ngrams = sum(d - l + 1 for l in range(1, MAX_ORDER + 1))  # 70 for d=16, MAX_ORDER=5
    indices = np.full((n, max_ngrams), -1, dtype=np.int32)
    valid_mask = np.zeros((n, max_ngrams), dtype=np.uint8)

    for i in range(n):
        ctx = X[i]
        pos = 0
        for l in range(1, MAX_ORDER + 1):
            for start in range(d - l + 1):
                h = fnv1a_hash(ctx[start:start+l], mask)
                indices[i, pos] = h
                valid_mask[i, pos] = 1
                pos += 1

    # Model parameters
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    order = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            B = len(idx)
            # Gather batch indices and masks
            batch_idx = indices[idx]          # (B, max_ngrams)
            batch_mask = valid_mask[idx]      # (B, max_ngrams)

            # Compute scores: sum of weight rows for each n-gram
            # Use masked sum via multiplication
            W_batch = W[batch_idx]            # (B, max_ngrams, C)
            W_batch *= batch_mask[:, :, None]
            scores = W_batch.sum(axis=1) + b  # (B, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), y[idx]] -= 1.0
            probs /= B

            # Gradient for W: scatter-add probs to corresponding rows
            # Flatten valid positions
            flat_idx = batch_idx[batch_mask.astype(bool)]          # (total_ngrams,)
            flat_grad = np.repeat(probs, batch_mask.sum(axis=1), axis=0)  # (total_ngrams, C)
            grad_W = np.zeros_like(W)
            np.add.at(grad_W, flat_idx, flat_grad)
            grad_W += L2 * W

            grad_b = probs.sum(axis=0)

            # Adam update
            t += 1
            for param, grad, m, v in [(W, grad_W, mW, vW), (b, grad_b, mb, vb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights file
    magic = 0x484E474D  # "HNGM"
    header = struct.pack("<5i", magic, D, MAX_ORDER, C, d)
    out = header + b.astype("<f4").tobytes() + W.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a(const unsigned char *data, int len, uint32_t mask) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h & mask;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E474D) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], MAX_ORDER = hd[2], C = hd[3], d = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + (long)C * 4 + (long)D * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 5);
    const float *W = bias + C;
    uint32_t mask = (uint32_t)D - 1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[65];  // C <= 65

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *ctx = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int l = 1; l <= MAX_ORDER; l++) {
            for (int start = 0; start <= d - l; start++) {
                uint32_t h = fnv1a(ctx + start, l, mask);
                const float *row = W + (long)h * C;
                for (int c = 0; c < C; c++) scores[c] += row[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```