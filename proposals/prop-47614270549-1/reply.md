```hypothesis
Family: label-embmlp — a shared character embedding (65×32) fed into a two-layer MLP (16·32→128 ReLU → 65) trained with Adam.
Why: Distributed embeddings capture character similarities (e.g., vowels, punctuation) and the hidden layer models positional interactions, which n-grams miss with only 16 bytes of context.
Failure signal: Dev accuracy ≤ 0.52 or CPU cost per item ≥ label-kn's (≈130k Ir/item) would show the approach doesn't justify its complexity.
```

```python
"""label-embmlp: shared embedding + 1-hidden-layer MLP for 16-byte context → next char (65 classes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters
EMB_DIM = 32
HIDDEN = 128
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600_000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x454D4231  # "EMB1" little-endian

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
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # Build byte -> class index map (0..64)
    byte_to_idx = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # already 0..64
    n = X_bytes.shape[0]

    # Map input bytes to class indices (should all be valid)
    X = byte_to_idx[X_bytes].astype(np.int32)  # (n, 16)

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (C, EMB_DIM)) * math.sqrt(6.0 / C)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * EMB_DIM, HIDDEN)) * math.sqrt(6.0 / (d * EMB_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-allocate buffers
    emb_concat = np.empty((BATCH, d * EMB_DIM), np.float32)
    hidden = np.empty((BATCH, HIDDEN), np.float32)
    logits = np.empty((BATCH, C), np.float32)
    probs = np.empty((BATCH, C), np.float32)
    grad_logits = np.empty((BATCH, C), np.float32)
    grad_hidden = np.empty((BATCH, HIDDEN), np.float32)
    grad_emb_concat = np.empty((BATCH, d * EMB_DIM), np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            xb = X[idx]
            yb = y[idx]

            # Forward: embedding lookup
            emb_concat[:bs] = emb[xb].reshape(bs, d * EMB_DIM)
            # Hidden layer
            np.dot(emb_concat[:bs], W1, out=hidden[:bs])
            hidden[:bs] += b1
            np.maximum(hidden[:bs], 0, out=hidden[:bs])  # ReLU
            # Output layer
            np.dot(hidden[:bs], W2, out=logits[:bs])
            logits[:bs] += b2
            # Softmax + cross-entropy gradient
            max_logits = logits[:bs].max(axis=1, keepdims=True)
            np.exp(logits[:bs] - max_logits, out=probs[:bs])
            probs[:bs] /= probs[:bs].sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits[:bs] = probs[:bs] / bs

            # Backward: output layer
            grad_W2 = hidden[:bs].T @ grad_logits[:bs]
            grad_b2 = grad_logits[:bs].sum(axis=0)
            np.dot(grad_logits[:bs], W2.T, out=grad_hidden[:bs])
            grad_hidden[:bs] *= (hidden[:bs] > 0)
            # Hidden layer
            grad_W1 = emb_concat[:bs].T @ grad_hidden[:bs]
            grad_b1 = grad_hidden[:bs].sum(axis=0)
            np.dot(grad_hidden[:bs], W1.T, out=grad_emb_concat[:bs])
            # Embedding gradients (scatter-add)
            grad_emb = np.zeros_like(emb)
            # Reshape to (bs, d, EMB_DIM) and accumulate per position
            grad_emb_concat_3d = grad_emb_concat[:bs].reshape(bs, d, EMB_DIM)
            for pos in range(d):
                np.add.at(grad_emb, xb[:, pos], grad_emb_concat_3d[:, pos])

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * gr * gr
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights
    # Order: emb (C, EMB_DIM), W1 (d*EMB_DIM, HIDDEN), b1 (HIDDEN), W2 (HIDDEN, C), b2 (C)
    flat = np.concatenate([p.ravel() for p in params]).astype("<f4")
    header = struct.pack("<5i", MAGIC, d, EMB_DIM, HIDDEN, C)
    open(sys.argv[4], "wb").write(header + flat.tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Hard-coded mapping from byte value (0..255) to class index (0..64), -1 for unknown.
 * Matches the class_chars order in the task card. */
static const int8_t byte_to_idx[256] = {
    [-1 ... 255] = -1,
    ['\n'] = 0,
    [' '] = 1,
    ['!'] = 2,
    ['$'] = 3,
    ['&'] = 4,
    ['\''] = 5,
    [','] = 6,
    ['-'] = 7,
    ['.'] = 8,
    ['3'] = 9,
    [':'] = 10,
    [';'] = 11,
    ['?'] = 12,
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)C * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)C * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int pos_i = 0; pos_i < d; pos_i++) {
            int idx = byte_to_idx[xi[pos_i]];
            if (idx < 0) { fprintf(stderr, "invalid byte %d at pos %d\n", xi[pos_i], pos_i); return 3; }
            const float *e = emb + (long)idx * E;
            memcpy(emb_concat + pos_i * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d * E; j++) sum += emb_concat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```