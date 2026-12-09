```hypothesis
Family: label-ngramnn. A two-layer MLP on hashed n-gram features (orders 1–4) from the 16-byte context.
Kneser-Ney captures n-gram statistics linearly; a neural net can learn non-linear interactions and context-dependent weighting of n-grams.
If dev accuracy does not exceed 0.5157 (label-kn), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 2048          # feature hash size
H = 256           # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hash parameters
HASH_MULT = 67
HASH_MOD = 2**64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_mapping(class_chars):
    """Map ASCII byte value -> class index."""
    mapping = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def hash_ngram(ngram, D):
    h = 0
    for x in ngram:
        h = (h * HASH_MULT + x) & (HASH_MOD - 1)
    return h % D

def compute_features(context_bytes, mapping, D):
    """context_bytes: length-16 bytes object. Returns dense float32 vector of size D."""
    # Convert to class indices
    idxs = [mapping[b] for b in context_bytes]
    feat = np.zeros(D, dtype=np.float32)
    # n-grams of order 1 to 4
    for n in range(1, 5):
        for start in range(0, 17 - n):
            ngram = tuple(idxs[start:start+n])
            h = hash_ngram(ngram, D)
            feat[h] += 1.0
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    mapping = build_mapping(class_chars)
    C = card["classes"]

    # Load data
    X_bytes = records(sys.argv[2])   # list of 16-byte contexts
    y_bytes = records(sys.argv[3])   # list of 1-byte targets
    n = len(X_bytes)
    assert n == len(y_bytes)

    # Build feature matrix
    X = np.zeros((n, D), dtype=np.float32)
    for i, ctx in enumerate(X_bytes):
        X[i] = compute_features(ctx, mapping, D)
    y = np.array([b[0] for b in y_bytes], dtype=np.int64)
    # Map target bytes to class indices
    y = np.array([mapping[b] for b in y_bytes], dtype=np.int64)

    # Initialize weights
    rng = np.random.default_rng(SEED)
    W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [W1, b1, W2, b2]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward
            hidden = xb @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            # Backward
            grad_W2 = hidden_relu.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_hidden_relu = probs @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = xb.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            # L2 regularization
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: "NGNN" = 0x4E474E4E
    out = struct.pack("<4i", 0x4E474E4E, D, H, C)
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

/* Hash an n-gram (array of class indices, length n) to [0, D-1] */
static uint32_t hash_ngram(const uint8_t *ngram, int n, uint32_t D) {
    uint64_t h = 0;
    for (int i = 0; i < n; i++) h = h * 67 + ngram[i];
    return h % D;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4E474E4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16 + 4L * ((long)D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    /* Byte value -> class index mapping (from class_chars in card) */
    static uint8_t byte_to_class[256];
    memset(byte_to_class, 0, 256);
    const char *class_chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) byte_to_class[(unsigned char)class_chars[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        /* Convert context bytes to class indices */
        uint8_t idxs[16];
        for (int j = 0; j < 16; j++) idxs[j] = byte_to_class[xi[j]];
        /* Compute n-gram features */
        memset(feat, 0, D * sizeof(float));
        for (int n = 1; n <= 4; n++) {
            for (int start = 0; start <= 16 - n; start++) {
                uint32_t h = hash_ngram(idxs + start, n, D);
                feat[h] += 1.0f;
            }
        }
        /* hidden = ReLU(feat @ W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int d = 0; d < D; d++) sum += feat[d] * W1[(long)d * H + u];
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }
        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```