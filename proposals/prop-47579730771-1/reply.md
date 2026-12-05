```hypothesis
Family: positional-hashed-ngram-mlp (PHN-MLP). Learns distributed embeddings for 58 positional n-grams (lengths 1–4 at each of 16 context positions) via a shared 8192×32 hash table, summed and passed through a 32→64→65 ReLU MLP. Unlike Kneser-Ney's discrete backoff, this generalizes across similar n-grams and positions end-to-end. Failure if dev accuracy ≤ 0.5157 (KN) or inference > 2× label-linear cost.
```

```python
import json, math, struct, sys

import numpy as np

K, D, H = 8192, 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 128, 600000, 20
P3 = 131

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_ngrams_batch(ctx, pos, length, K):
    B = ctx.shape[0]
    h = np.full(B, pos, dtype=np.uint64)
    h = h * P3 + length
    for k in range(length):
        h = h * P3 + ctx[:, pos - length + 1 + k].astype(np.uint64)
    return (h % K).astype(np.int32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    emb = rng.normal(0, 0.01, (K, D)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0/D), (D, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    ngram_specs = [(p, l) for p in range(16) for l in range(1, min(5, p+2))]
    S = len(ngram_specs)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            all_h_idx = np.stack([hash_ngrams_batch(xb, p, l, K) for p, l in ngram_specs], axis=0)
            emb_sum = emb[all_h_idx].sum(axis=0)

            h_pre = emb_sum @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T * (h_pre > 0)

            dW1 = emb_sum.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)
            demb_sum = dh @ W1.T

            demb = np.zeros_like(emb)
            demb_flat = demb.ravel()
            all_h_idx_flat = all_h_idx.ravel()
            demb_sum_rep = np.tile(demb_sum, (S, 1))
            indices = (all_h_idx_flat[:, None] * D + np.arange(D)).ravel()
            np.add.at(demb_flat, indices, demb_sum_rep.ravel())
            demb += L2 * emb

            grads = [demb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x484E474D
    out = struct.pack("<5i", magic, K, D, H, C)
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

#define P3 131ULL

static uint32_t hash_ngram(const unsigned char *ctx, int pos, int length, uint32_t K) {
    uint64_t h = (uint64_t)pos;
    h = h * P3 + (uint64_t)length;
    for (int k = 0; k < length; k++)
        h = h * P3 + (uint64_t)ctx[pos - length + 1 + k];
    return (uint32_t)(h % K);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x484E474D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], D = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + (long)K*D*4 + (long)D*H*4 + H*4 + (long)H*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *emb = ptr; ptr += (long)K * D;
    float *W1 = ptr; ptr += (long)D * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += (long)H * C;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2],