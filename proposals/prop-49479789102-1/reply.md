```hypothesis
The positional hashed n-gram model with a small MLP (label-posngram) captures local character patterns at specific positions via learned embeddings and non-linear combination. It should outperform Kneser-Ney by learning distributed representations of n-grams and their interactions without data sparsity, thanks to hashing. If it fails to beat 0.5157, it may be because hashing collisions lose too much information or the model capacity (embedding size, hidden layer) is insufficient for the task.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split, then fixed for final training)
V = 20000          # hash table size
D = 32             # embedding dimension
H = 64             # hidden layer size
MAX_ORDER = 5      # maximum n-gram order
SEED = 42
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20

FNV_OFFSET = 0x811c9dc5
FNV_PRIME  = 0x01000193

def fnv1a_hash(bytes_seq, length):
    h = FNV_OFFSET
    for i in range(length):
        h ^= bytes_seq[i]
        h = (h * FNV_PRIME) & 0xFFFFFFFF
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Generate salts for each position (0-15) and order (1..MAX_ORDER)
    # We'll store as a flat array of length 16 * MAX_ORDER
    salts = rng.integers(0, 2**32, size=16 * MAX_ORDER, dtype=np.uint32)

    # Precompute hash indices for each example
    # For each example, we have ngrams = sum_{o=1..MAX_ORDER} (16 - o + 1) = 70
    ngrams_per_example = sum(16 - o + 1 for o in range(1, MAX_ORDER+1))
    hash_indices = np.zeros((n, ngrams_per_example), dtype=np.int32)

    for i in range(n):
        ctx = X[i]
        idx = 0
        for order in range(1, MAX_ORDER+1):
            for pos in range(order-1, 16):
                ngram = ctx[pos-order+1:pos+1]
                h = fnv1a_hash(ngram, order)
                salt = salts[(pos) * MAX_ORDER + (order-1)]
                hash_indices[i, idx] = (h ^ salt) % V
                idx += 1

    # Model parameters
    E = (rng.normal(0, 0.1, (V, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0/D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_hash = hash_indices[idx]          # (B, 70)
            yy = y[idx]                             # (B,)

            # Sum embeddings
            B = len(idx)
            summed = np.zeros((B, D), dtype=np.float32)
            for b in range(B):
                summed[b] = E[batch_hash[b]].sum(axis=0)

            # Forward
            h = np.maximum(summed @ W1 + b1, 0)      # (B, H)
            logits = h @ W2 + b2                     # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            # Backprop
            gW2 = h.T @ probs + L2 * W2
            gb2 = probs.sum(axis=0)
            gh = probs @ W2.T
            gh *= (h > 0)
            gW1 = summed.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)
            gsummed = gh @ W1.T
            gE = np.zeros_like(E)
            for b in range(B):
                np.add.at(gE, batch_hash[b], gsummed[b])

            grads = [gE, gW1, gb1, gW2, gb2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Magic: 0x504E474D ('PNGM')
    # int32: V, D, H, C, MAX_ORDER
    # salts: 16 * MAX_ORDER uint32
    # E: V * D float32
    # W1: D * H float32
    # b1: H float32
    # W2: H * C float32
    # b2: C float32
    magic = 0x504E474D
    header = struct.pack("<5i", magic, V, D, H, C, MAX_ORDER)
    salts_bytes = salts.astype("<u4").tobytes()
    E_bytes = E.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + salts_bytes + E_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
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
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 24 || hd[0] != 0x504E474D) { fprintf(stderr, "bad weights\n"); return 3; }
    int V = hd[1], D = hd[2], H = hd[3], C = hd[4], MAX_ORDER = hd[5];
    if (C < 1 || C > 256 || V <= 0 || D <= 0 || H <= 0 || MAX_ORDER <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t offset = 24; // 6 * 4 bytes
    uint32_t *salts = (uint32_t *)(wb + offset);
    offset += 16 * MAX_ORDER * 4;
    float *E = (float *)(wb + offset);
    offset += (size_t)V * D * 4;
    float *W1 = (float *)(wb + offset);
    offset += (size_t)D * H * 4;
    float *b1 = (float *)(wb + offset);
    offset += H * 4;
    float *W2 = (float *)(wb + offset);
    offset += (size_t)H * C * 4;
    float *b2 = (float *)(wb + offset);
    offset += C * 4;
    if (offset != (size_t)nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = malloc(sizeof(float) * D);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // zero summed
        for (int d = 0; d < D; d++) summed[d] = 0.0f;

        // iterate n-grams
        for (int order = 1; order <= MAX_ORDER; order++) {
            for (int p = order - 1; p < 16; p++) {
                uint32_t hval = fnv1a(xi + p - order + 1, order);
                uint32_t salt = salts[p * MAX_ORDER + (order - 1)];
                uint32_t idx = (hval ^ salt) % V;
                const float *e = E + (size_t)idx * D;
                for (int d = 0; d < D; d++) summed[d] += e[d];
            }
        }

        // hidden layer
        for (int u = 0; u < H; u++) {
            float acc = b1[u];
            for (int d = 0; d < D; d++) acc += summed[d] * W1[(size_t)d * H + u];
            h[u] = acc > 0.0f ? acc : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * W2[(size_t)u * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```