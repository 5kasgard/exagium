```hypothesis
Family: label-hashmlp (hashed n-gram MLP). It hashes all 16 suffix n-grams of the 16-byte context into a fixed-size table, then uses a one-hidden-layer ReLU MLP. This captures variable-order n-gram statistics like Kneser-Ney but with neural generalization and low inference cost (sparse first layer). If dev accuracy ≤ 0.5157 (label-kn) or Ir/item > 50000, the hypothesis fails.
```
```python
"""label-hashmlp: hashed n-gram MLP for next-character prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x484D4C50, H, M, C, d; then float32 W1[H,M], b1[M], W2[M,C], b2[C]."""
import json, math, struct, sys

import numpy as np

# FNV-1a 32-bit hash
FNV_OFFSET = 2166136261
FNV_PRIME = 16777619

def fnv1a_bytes(data, H):
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFF
    return h % H

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_hash_indices(X, H, d):
    """X: (n, d) uint8. Returns (n, d) int32 hash indices for suffixes length 1..d."""
    n = X.shape[0]
    idx = np.zeros((n, d), dtype=np.uint32)
    for i in range(n):
        for L in range(1, d+1):
            idx[i, L-1] = fnv1a_bytes(X[i, d-L:d], H)
    return idx

def sgd_step(z, y, W1, b1, W2, b2, L2):
    """z: (B, M) hidden after ReLU, y: (B,) int. Returns grads and loss."""
    B = z.shape[0]
    C = W2.shape[1]
    # logits
    logits = z @ W2 + b2  # (B, C)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    # cross-entropy gradient
    probs[np.arange(B), y] -= 1.0
    probs /= B
    # grads
    gW2 = z.T @ probs + L2 * W2
    gb2 = probs.sum(axis=0)
    gz = probs @ W2.T  # (B, M)
    gz[z == 0] = 0.0   # ReLU backward
    gW1 = np.zeros_like(W1)
    gb1 = np.zeros_like(b1)
    # sparse grad for W1: we accumulate per hash index later
    return gW1, gb1, gW2, gb2, gz, -np.log(probs[np.arange(B), y] + 1e-12).mean()

def train_model(X, y, hash_idx, H, M, C, d, rng, lr=3e-3, l2=1e-4, batch=64, epochs=100, samples=600000):
    n = X.shape[0]
    # init
    W1 = (rng.uniform(-1, 1, (H, M)) * math.sqrt(6.0 / H)).astype(np.float32)
    b1 = np.zeros(M, np.float32)
    W2 = (rng.uniform(-1, 1, (M, C)) * math.sqrt(6.0 / M)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(epochs, math.ceil(samples / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            B = len(idx)
            # forward
            hidden = np.zeros((B, M), np.float32)
            for b in range(B):
                h = b1.copy()
                for k in range(d):
                    h += W1[hash_idx[idx[b], k]]
                hidden[b] = np.maximum(h, 0)
            # backward
            gW1, gb1, gW2, gb2, gz, _ = sgd_step(hidden, y[idx], W1, b1, W2, b2, l2)
            # sparse grad for W1
            gW1.fill(0)
            for b in range(B):
                for k in range(d):
                    gW1[hash_idx[idx[b], k]] += gz[b]
            gW1 += l2 * W1
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_model(X, y, hash_idx, H, M, C, d, params):
    W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for i in range(n):
        h = b1.copy()
        for k in range(d):
            h += W1[hash_idx[i, k]]
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    rng = np.random.default_rng(1)
    # grid search on tuning split
    best_acc, best_params, best_H, best_M = -1, None, 0, 0
    for H in [2048, 4096]:
        for M in [64, 128]:
            hash_idx_train = compute_hash_indices(X_train, H, d)
            hash_idx_tune = compute_hash_indices(X_tune, H, d)
            params = train_model(X_train, y_train, hash_idx_train, H, M, C, d, rng, epochs=5, samples=min(600000, 5*len(X_train)))
            acc = eval_model(X_tune, y_tune, hash_idx_tune, H, M, C, d, params)
            if acc > best_acc:
                best_acc, best_params, best_H, best_M = acc, params, H, M
    # retrain on full data with best H, M
    hash_idx_full = compute_hash_indices(X, best_H, d)
    final_params = train_model(X, y, hash_idx_full, best_H, best_M, C, d, rng)
    # write weights
    W1, b1, W2, b2 = final_params
    magic = 0x484D4C50  # "HMLP"
    out = struct.pack("<5i", magic, best_H, best_M, C, d)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-hashmlp infer.c: ./infer weights.bin in.rec N
 * Reads N input records (each 16 bytes), writes N output records (1 byte class index). */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* FNV-1a 32-bit hash, modulo H */
static uint32_t fnv1a(const unsigned char *data, int len, uint32_t H) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h % H;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484D4C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], M = hd[2], C = hd[3], d = hd[4];
    if (C < 1 || C > 256 || d != 16 || H < 1 || M < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4UL * ((size_t)H * M + M + (size_t)M * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + (size_t)H * M;
    const float *W2 = b1 + M;
    const float *b2 = W2 + (size_t)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * M);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* compute hidden = ReLU(b1 + sum_{L=1..d} W1[hash(suffix_L)]) */
        memcpy(hidden, b1, M * sizeof(float));
        for (int L = 1; L <= d; L++) {
            uint32_t h = fnv1a(xi + d - L, L, H);
            const float *row = W1 + (size_t)h * M;
            for (int m = 0; m < M; m++) hidden[m] += row[m];
        }
        for (int m = 0; m < M; m++) if (hidden[m] < 0) hidden[m] = 0;
        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int m = 0; m < M; m++) sum += hidden[m] * W2[(size_t)m * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```