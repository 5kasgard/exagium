```hypothesis
Family: hashed-ngram (discriminative hashed 3-gram embeddings + linear head).
Why: Anomalies (spikes, level shifts, frequency changes) manifest as distinctive local 3-gram patterns in the quantized sinusoid. A shared hash table of 3-gram embeddings (K=2048, W=32) captures these translation-invariantly with far fewer parameters than a CNN. Training is a single Adam pass on summed embeddings; inference is 64 hash lookups + 32-d dot product (~2500 insns/item).
Failure signal: dev accuracy < 0.985 or instructions/item > 10000.
```
```python
"""Hashed 3-gram embedding + linear head for fixed-length byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x484E4731, d, K, W, C, R; float32 emb[K][W], W_out[W][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

K, W, R = 2048, 32, 1          # hash table size, embedding dim, n-gram radius (3-gram)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
HASH_MULT = 257                # prime > 256 for polynomial rolling hash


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and R == 1

    rng = np.random.default_rng(SEED)

    # Precompute hash index for every position of every sample
    # Trigram at j uses bytes at j-1, j, j+1 with clamping
    n = X.shape[0]
    hash_idx = np.empty((n, d), dtype=np.int32)
    for j in range(d):
        b0 = X[:, max(0, j - 1)]
        b1 = X[:, j]
        b2 = X[:, min(d - 1, j + 1)]
        h = (b0.astype(np.int64) * (HASH_MULT * HASH_MULT) +
             b1.astype(np.int64) * HASH_MULT +
             b2.astype(np.int64)) % K
        hash_idx[:, j] = h.astype(np.int32)

    # Parameters
    emb = (rng.uniform(-1, 1, (K, W)) * math.sqrt(6.0 / (K + W))).astype(np.float32)
    W_out = (rng.uniform(-1, 1, (W, C)) * math.sqrt(6.0 / (W + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [emb, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            h_idx = hash_idx[idx]                 # [B, d]
            yy = y[idx]                           # [B]

            # Sum embeddings for each sample: [B, W]
            summed = np.zeros((len(idx), W), np.float32)
            for j in range(d):
                summed += emb[h_idx[:, j]]

            # Forward
            logits = summed @ W_out + b_out       # [B, C]
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # [B, C]

            # Gradients
            grad_W_out = summed.T @ grad_logits + L2 * W_out   # [W, C]
            grad_b_out = grad_logits.sum(axis=0)               # [C]
            grad_summed = grad_logits @ W_out.T                # [B, W]

            # Scatter grad_summed into grad_emb
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb, h_idx[:, j], grad_summed)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x484E4731  # 'HNG1'
    header = struct.pack("<6i", magic, d, K, W, C, R)
    body = (emb.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() +
            b_out.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Hashed 3-gram embedding + linear head: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], W = hd[3], C = hd[4], R = hd[5];
    if (d != 64 || C != 2 || R != 1 || K != 2048 || W != 32) {
        fprintf(stderr, "unexpected header values\n"); return 3;
    }
    long expected = 24L + 4L * ((long)K * W + (long)W * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_out = emb + (long)K * W;
    const float *b_out = W_out + (long)W * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = calloc(W, sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(acc, 0, W * sizeof(float));
        for (int j = 0; j < d; j++) {
            int j0 = j - 1; if (j0 < 0) j0 = 0;
            int j2 = j + 1; if (j2 >= d) j2 = d - 1;
            uint32_t b0 = xi[j0], b1 = xi[j], b2 = xi[j2];
            uint32_t h = (b0 * 66049u + b1 * 257u + b2) % (uint32_t)K;  // 257^2 = 66049
            const float *e = emb + (long)h * W;
            for (int w = 0; w < W; w++) acc[w] += e[w];
        }

        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int w = 0; w < W; w++) {
            float aw = acc[w];
            for (int c = 0; c < C; c++) scores[c] += aw * W_out[(long)w * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```