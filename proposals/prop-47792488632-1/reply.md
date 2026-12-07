```hypothesis
Family: label-embed-mlp – a two-layer MLP on learned character embeddings.
Why: Character-level language modeling benefits from dense representations that capture similarity between characters (e.g., vowels, consonants) and from a hidden layer that can model longer-range interactions beyond fixed n-grams. This should surpass Kneser-Ney's fixed-context counting.
Failure signal: Dev accuracy ≤ 0.52 (Kneser-Ney achieves 0.5157) would indicate the architecture or capacity is insufficient.
```

```python
"""label-embed-mlp: Embedding + two-layer MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
D = 64          # embedding dimension
H = 256         # hidden layer size
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x454D4245  # 'EMBE' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]          # 65
    d = card["input"]["bytes"]   # 16

    # Map each byte value to class index 0..64
    byte_to_idx = {ord(ch): i for i, ch in enumerate(class_chars)}

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Convert input bytes to class indices
    X_idx = np.vectorize(byte_to_idx.get)(X_bytes)  # (N, d), values 0..64

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (C, D)
    E = (rng.normal(0, 1/math.sqrt(D), size=(C, D))).astype(np.float32)
    # W1: (d*D, H), He init
    W1 = (rng.normal(0, math.sqrt(2.0/(d*D)), size=(d*D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C), He init
    W2 = (rng.normal(0, math.sqrt(2.0/H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    # Adam state: m, v for each param
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_idx = X_idx[idx]          # (B, d)
            yy = y[idx]                 # (B,)

            # Forward
            # Embedding lookup: (B, d, D)
            emb = E[x_idx]              # (B, d, D)
            x = emb.reshape(len(idx), -1)  # (B, d*D)
            h_pre = x @ W1 + b1         # (B, H)
            h = np.maximum(h_pre, 0)    # ReLU
            logits = h @ W2 + b2        # (B, C)

            # Softmax + cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = x.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradients: scatter-add
            grad_E = np.zeros_like(E)
            grad_emb = grad_h @ W1.T  # (B, d*D)
            grad_emb = grad_emb.reshape(len(idx), d, D)
            # Accumulate gradients for each embedding index
            np.add.at(grad_E, x_idx, grad_emb)
            grad_E += L2 * E

            grads = [grad_E, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    # Header: magic, d, D, H, C (5 int32)
    header = struct.pack("<5i", MAGIC, d, D, H, C)
    # Data order: E (C*D), W1 (d*D*H), b1 (H), W2 (H*C), b2 (C)
    data = (E.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x454D4245), d, D, H, C; then float32 arrays
 *   E[C][D], W1[d*D][H], b1[H], W2[H][C], b2[C] (all little-endian). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

/* Mapping from raw byte (ASCII) to class index 0..64.
 * Class order from card: \n, space, !, $, &, ', ,, -, ., 3, :, ;, ?, A..Z, a..z */
static const uint8_t byte_to_idx[256] = {
    [10]=0,  [32]=1,  [33]=2,  [36]=3,  [38]=4,  [39]=5,  [44]=6,  [45]=7,
    [46]=8,  [51]=9,  [58]=10, [59]=11, [63]=12,
    [65]=13, [66]=14, [67]=15, [68]=16, [69]=17, [70]=18, [71]=19, [72]=20,
    [73]=21, [74]=22, [75]=23, [76]=24, [77]=25, [78]=26, [79]=27, [80]=28,
    [81]=29, [82]=30, [83]=31, [84]=32, [85]=33, [86]=34, [87]=35, [88]=36,
    [89]=37, [90]=38,
    [97]=39, [98]=40, [99]=41, [100]=42, [101]=43, [102]=44, [103]=45, [104]=46,
    [105]=47, [106]=48, [107]=49, [108]=50, [109]=51, [110]=52, [111]=53, [112]=54,
    [113]=55, [114]=56, [115]=57, [116]=58, [117]=59, [118]=60, [119]=61, [120]=62,
    [121]=63, [122]=64
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C != 65 || d != 16 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + (size_t)C * D * 4
        + (size_t)d * D * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (size_t)C * D;
    const float *b1 = W1 + (size_t)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc((size_t)d * D * sizeof(float));
    float *hidden = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Concatenate embeddings */
        for (int j = 0; j < d; j++) {
            uint8_t idx = byte_to_idx[xi[j]];
            const float *e = E + (size_t)idx * D;
            memcpy(emb_concat + j * D, e, D * sizeof(float));
        }

        /* Hidden layer: h = ReLU(emb_concat * W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * D; v++) sum += emb_concat[v] * W1[(size_t)v * H + u];
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* Output layer: logits = hidden * W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```