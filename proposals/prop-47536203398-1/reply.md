```hypothesis
Family: label-embedmlp (positional character embeddings + one ReLU layer).
Why: The task is character-level next-character prediction with 16-byte context. Kneser-Ney (label-kn) captures local n-gram statistics well but cannot model longer-range interactions or non-linear feature combinations. A small MLP on learned positional embeddings can capture such patterns while remaining extremely fast at inference (few thousand FLOPs/item). The embedding layer reduces the input dimensionality from 16*65 one-hot to 16*E dense vectors, improving generalization and allowing the hidden layer to learn cross-position features.
Failure indication: If dev accuracy <= 0.5157 (label-kn) or CPU cost per item exceeds label-kn by >2x, the hypothesis is not supported.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 16          # embedding dimension per position
H = 64          # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
MAX_EPOCHS = 30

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
    class_chars = card["class_chars"]   # list of 65 single-character strings

    # Build byte->class mapping (0..64), -1 for unseen
    byte_to_class = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)

    # Convert to class indices
    X = byte_to_class[X_bytes]          # (N, d)
    y = byte_to_class[y_bytes]          # (N,)

    # Sanity: all mapped
    assert (X >= 0).all() and (y >= 0).all(), "unmapped byte in training data"

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: [d, C, E]
    emb = (rng.normal(0, 0.01, (d, C, E))).astype(np.float32)
    # W1: [d*E, H]  He init for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: [H, C]    He init
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute flattened embedding indices for fast gathering
    # For each position j, class c -> offset in flattened emb matrix (d*C*E)
    # We'll just use loops; n is only 24000.

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]      # (B, d)
            yb = y[idx]      # (B,)

            # Forward: gather embeddings -> (B, d*E)
            B = xb.shape[0]
            flat_emb = np.zeros((B, d * E), np.float32)
            for j in range(d):
                flat_emb[:, j*E:(j+1)*E] = emb[j, xb[:, j]]

            # Hidden layer
            h_pre = flat_emb @ W1 + b1
            h = np.maximum(h_pre, 0)

            # Output
            logits = h @ W2 + b2

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Gradient on logits
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = flat_emb.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradients
            grad_emb = np.zeros_like(emb)
            grad_flat_emb = grad_h @ W1.T
            for j in range(d):
                g_j = grad_flat_emb[:, j*E:(j+1)*E]
                # Accumulate per class
                np.add.at(grad_emb[j], xb[:, j], g_j)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Magic: 0x454D424C ("LBME")
    magic = 0x454D424C
    header = struct.pack("<5i", magic, d, E, H, C)
    out = bytearray(header)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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

/* byte -> class index (0..64), -1 for invalid */
static const int8_t byte_to_class[256] = {
    [-1 ... 255] = -1,
    ['\n'] = 0, [' '] = 1, ['!'] = 2, ['$'] = 3, ['&'] = 4, ['\''] = 5,
    [','] = 6, ['-'] = 7, ['.'] = 8, ['3'] = 9, [':'] = 10, [';'] = 11, ['?'] = 12,
    ['A'] = 13, ['B'] = 14, ['C'] = 15, ['D'] = 16, ['E'] = 17, ['F'] = 18,
    ['G'] = 19, ['H'] = 20, ['I'] = 21, ['J'] = 22, ['K'] = 23, ['L'] = 24,
    ['M'] = 25, ['N'] = 26, ['O'] = 27, ['P'] = 28, ['Q'] = 29, ['R'] = 30,
    ['S'] = 31, ['T'] = 32, ['U'] = 33, ['V'] = 34, ['W'] = 35, ['X'] = 36,
    ['Y'] = 37, ['Z'] = 38,
    ['a'] = 39, ['b'] = 40, ['c'] = 41, ['d'] = 42, ['e'] = 43, ['f'] = 44,
    ['g'] = 45, ['h'] = 46, ['i'] = 47, ['j'] = 48, ['k'] = 49, ['l'] = 50,
    ['m'] = 51, ['n'] = 52, ['o'] = 53, ['p'] = 54, ['q'] = 55, ['r'] = 56,
    ['s'] = 57, ['t'] = 58, ['u'] = 59, ['v'] = 60, ['w'] = 61, ['x'] = 62,
    ['y'] = 63, ['z'] = 64
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    size_t emb_sz = (size_t)d * C * E;
    size_t W1_sz = (size_t)d * E * H;
    size_t b1_sz = H;
    size_t W2_sz = (size_t)H * C;
    size_t b2_sz = C;
    size_t expected = 20 + 4 * (emb_sz + W1_sz + b1_sz + W2_sz + b2_sz);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float *emb = ptr; ptr += emb_sz;
    float *W1 = ptr; ptr += W1_sz;
    float *b1 = ptr; ptr += b1_sz;
    float *W2 = ptr; ptr += W2_sz;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *flat_emb = malloc(sizeof(float) * d * E);
    float *h_pre = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Gather embeddings
        for (int j = 0; j < d; j++) {
            int cls = byte_to_class[xi[j]];
            if (cls < 0) { fprintf(stderr, "invalid byte %d at pos %d\n", xi[j], j); return 3; }
            const float *src = emb + ((size_t)j * C + cls) * E;
            memcpy(flat_emb + j * E, src, E * sizeof(float));
        }

        // Hidden layer: h_pre = flat_emb * W1 + b1
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += flat_emb[v] * W1[(size_t)v * H + u];
            h_pre[u] = sum;
            h[u] = sum > 0 ? sum : 0.0f;
        }

        // Output logits = h * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat_emb); free(h_pre); free(h); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```