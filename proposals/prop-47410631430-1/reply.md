```hypothesis
Family: label-hashlin (hashed linear n-gram). It extracts all character n-grams (1-5) from the 16-byte context, hashes them into a fixed-size weight matrix, and predicts the next character with a linear layer. This discriminative n-gram model captures local sequential patterns like Kneser-Ney but learns weighted combinations, potentially exceeding its accuracy with lower inference cost due to simple hash lookups and additions. Failure to beat 0.5157 dev accuracy would indicate that smoothed generative n-grams remain superior at this data scale.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on tuning split)
MAX_N = 5          # maximum n-gram length
D = 65536          # hash table size (power of two for fast modulo)
LR = 0.01          # learning rate
L2 = 1e-5          # L2 regularization
BATCH = 128        # minibatch size
EPOCHS = 20        # training epochs
SEED = 1           # random seed
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8  # Adam params

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fnv1a_hash(bytes_seq, mod):
    """32-bit FNV-1a hash modulo mod."""
    h = 0x811c9dc5
    for b in bytes_seq:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % mod

def compute_hashes(context, max_n, mod):
    """Return list of hashes for all n-grams (1..max_n) in context."""
    hashes = []
    L = len(context)
    for n in range(1, max_n + 1):
        for start in range(0, L - n + 1):
            hashes.append(fnv1a_hash(context[start:start+n], mod))
    return hashes

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    # Load data
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    N = X.shape[0]

    # Precompute hashes for all examples
    print(f"Precomputing hashes for {N} examples...", file=sys.stderr)
    all_hashes = [compute_hashes(X[i], MAX_N, D) for i in range(N)]

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_b = np.zeros_like(b)
    v_b = np.zeros_like(b)

    t = 0  # Adam step counter
    indices = np.arange(N)

    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for batch_start in range(0, N, BATCH):
            batch_idx = indices[batch_start:batch_start + BATCH]
            batch_size = len(batch_idx)

            # Accumulate gradients for touched hashes and bias
            grad_W_dict = {}
            grad_b = np.zeros(C, dtype=np.float32)

            for idx in batch_idx:
                hashes = all_hashes[idx]
                # Compute scores: b + sum W[h]
                scores = b.copy()
                for h in hashes:
                    scores += W[h]
                # Softmax
                scores -= scores.max()
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum()
                # Gradient: probs - onehot
                probs[y[idx]] -= 1.0
                # Accumulate
                grad_b += probs
                for h in hashes:
                    if h in grad_W_dict:
                        grad_W_dict[h] += probs
                    else:
                        grad_W_dict[h] = probs.copy()

            # Average gradients
            grad_b /= batch_size
            for h in grad_W_dict:
                grad_W_dict[h] /= batch_size

            # Adam update for bias
            t += 1
            m_b = BETA1 * m_b + (1 - BETA1) * grad_b
            v_b = BETA2 * v_b + (1 - BETA2) * (grad_b * grad_b)
            m_b_hat = m_b / (1 - BETA1 ** t)
            v_b_hat = v_b / (1 - BETA2 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + EPS)

            # Adam update for weights (only touched rows)
            for h, g in grad_W_dict.items():
                # Add L2 regularization gradient
                g += L2 * W[h]
                m_W[h] = BETA1 * m_W[h] + (1 - BETA1) * g
                v_W[h] = BETA2 * v_W[h] + (1 - BETA2) * (g * g)
                m_hat = m_W[h] / (1 - BETA1 ** t)
                v_hat = v_W[h] / (1 - BETA2 ** t)
                W[h] -= LR * m_hat / (np.sqrt(v_hat) + EPS)

        print(f"Epoch {epoch+1}/{EPOCHS} done", file=sys.stderr)

    # Write weights.bin
    # Format: magic (uint32), D, C, MAX_N, then W (D*C float32), then b (C float32)
    magic = 0x4841534C  # "HASH" in little-endian ASCII
    out = struct.pack("<4I", magic, D, C, MAX_N)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Weights written to {sys.argv[4]}", file=sys.stderr)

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

static uint32_t fnv1a_hash(const unsigned char *data, uint32_t len, uint32_t mod) {
    uint32_t h = 0x811c9dc5;
    for (uint32_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h % mod;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4841534C) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t D = hd[1], C = hd[2], MAX_N = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + (long)D * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Initialize scores with bias
        for (uint32_t c = 0; c < C; c++) scores[c] = b[c];

        // All n-grams 1..MAX_N
        for (uint32_t n = 1; n <= MAX_N; n++) {
            for (uint32_t start = 0; start + n <= 16; start++) {
                uint32_t h = fnv1a_hash(xi + start, n, D);
                const float *wrow = W + (long)h * C;
                for (uint32_t c = 0; c < C; c++) scores[c] += wrow[c];
            }
        }

        // Argmax
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```