```hypothesis
Family: label-hashngram (hashed n-gram linear model).
Why: The task is next-character prediction from 16 bytes of context. A linear model on one-hot position features (label-linear) ignores interactions between bytes. Explicit n-gram features (uni/bi/trigrams) capture local dependencies but explode in dimensionality. Feature hashing compresses n-grams into a fixed-size vector (D≈8192) with minimal collisions, allowing a linear model to learn interactions while staying fast and small. The hashing trick is deterministic, requires no vocabulary, and the resulting linear model is a drop-in replacement for label-linear with richer features.
Failure signal: If dev accuracy ≤ 0.3375 (label-linear) or inference cost > 2× label-linear, the hashing collisions or insufficient capacity hurt more than they help.
```

```python
"""Hashed n-gram linear model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: all contiguous n-grams of length 1..3 from the 16-byte context,
each prefixed by its start position (0..15). Hashed with FNV-1a to D buckets.
Linear multinomial logistic regression trained with Adam (L2=1e-4, lr=3e-3).
Hyperparameters (D) chosen on last 20% of train.in (tuning split), then
retrained on all data. Deterministic (seed=1), single-threaded, stdlib+numpy.
Weights format: magic=0x48415348, int32 D, int32 C, int32 max_ngram,
float32 W[D][C], float32 b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (after tuning on the tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAX_NGRAM = 3
D_GRID = [4096, 8192, 16384]  # will be evaluated on tuning split

FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193

def fnv1a_32(buf: bytes) -> int:
    h = FNV_OFFSET
    for b in buf:
        h ^= b
        h = (h * FNV_PRIME) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def make_features(X, D):
    """X: (n, 16) uint8 -> dense float32 matrix (n, D)"""
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for i in range(n):
        ctx = X[i]
        for start in range(16):
            for length in range(1, MAX_NGRAM + 1):
                if start + length > 16:
                    break
                # prefix with start position
                key = bytes([start]) + ctx[start:start+length]
                idx = fnv1a_32(key) % D
                Z[i, idx] += 1.0
    return Z

def train_split(X, y, D, epochs, rng):
    n, C = X.shape[0], 65
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad_logits + L2 * W
            gb = grad_logits.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def eval_acc(X, y, W, b):
    logits = X @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_va, y_va = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_D, best_acc = D_GRID[0], -1.0
    # Quick grid search on tuning split (few epochs)
    for D in D_GRID:
        Z_tr = make_features(X_tr, D)
        Z_va = make_features(X_va, D)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
        W, b = train_split(Z_tr, y_tr, D, epochs, np.random.default_rng(SEED))
        acc = eval_acc(Z_va, y_va, W, b)
        if acc > best_acc:
            best_acc, best_D = acc, D

    # Retrain on all data with best_D
    Z_all = make_features(X_all, best_D)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = train_split(Z_all, y_all, best_D, epochs, np.random.default_rng(SEED))

    # Write weights
    magic = 0x48415348  # "HASH"
    out = struct.pack("<4i", magic, best_D, C, MAX_NGRAM)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Hashed n-gram linear model inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index.
 * Weights format (little-endian):
 *   uint32 magic = 0x48415348 ("HASH")
 *   uint32 D, uint32 C, uint32 max_ngram (3)
 *   float32 W[D][C] (row-major)
 *   float32 b[C]
 * Hash: FNV-1a 32-bit on (start_pos, byte1, byte2, ...) modulo D. */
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

static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48415348) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t D = hd[1], C = hd[2], max_ngram = hd[3];
    if (C < 1 || C > 256 || max_ngram != 3) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * D * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    unsigned char key[1 + 3];  // start_pos + up to 3 bytes
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(logits, 0, C * sizeof(float));
        for (int start = 0; start < 16; start++) {
            for (int len = 1; len <= 3; len++) {
                if (start + len > 16) break;
                key[0] = (unsigned char)start;
                memcpy(key + 1, xi + start, len);
                uint32_t h = fnv1a_32(key, 1 + len);
                uint32_t idx = h % D;
                const float *wrow = W + (long)idx * C;
                for (uint32_t c = 0; c < C; c++) logits[c] += wrow[c];
            }
        }
        for (uint32_t c = 0; c < C; c++) logits[c] += b[c];
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```