```hypothesis
Family: label-posmlp (Positional MLP). Each of the 16 context positions gets a private 256×16 embedding table; concatenated embeddings feed a 2-layer ReLU MLP (256→128→65). This captures position-specific byte distributions (e.g., line-start vs mid-word) and cross-position interactions that fixed-order n-grams and position-agnostic MLPs miss. If dev accuracy ≤ 0.5157, the hypothesis fails.
```
```python
"""Positional MLP for next-character prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded. 16 positions × private 256×16 embeddings → concat (256) → ReLU(128) → 65 logits.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(80, ceil(400000/n)). Exports pos_emb[16][256][16], W1[256][128], b1[128], W2[128][65], b2[65]."""
import json, math, struct, sys

import numpy as np

EMBED_DIM = 16
HIDDEN_DIM = 128
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 80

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
    d = card["input"]["bytes"]  # 16
    
    rng = np.random.default_rng(SEED)
    
    # Positional embeddings: d positions × 256 values × EMBED_DIM
    pos_emb = (rng.normal(0, 0.01, (d, 256, EMBED_DIM))).astype(np.float32)
    
    # MLP: input d*EMBED_DIM → HIDDEN_DIM → C
    inp_dim = d * EMBED_DIM
    W1 = (rng.normal(0, np.sqrt(2.0 / inp_dim), (inp_dim, HIDDEN_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    W2 = (rng.normal(0, np.sqrt(2.0 / (HIDDEN_DIM + C)), (HIDDEN_DIM, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    
    params = [pos_emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]  # (B, 16)
            y_batch = y[idx]  # (B,)
            B = len(idx)
            
            # Embedding lookup: (B, 16, 16) → (B, 256)
            emb = pos_emb[np.arange(d)[None, :], x_batch]  # (B, 16, 16)
            emb_flat = emb.reshape(B, -1)  # (B, 256)
            
            # Forward
            h = emb_flat @ W1 + b1  # (B, 128)
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2  # (B, 65)
            
            # Softmax + cross entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B
            
            # Backward
            dW2 = h_relu.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh_relu = dlogits @ W2.T
            dh = dh_relu * (h > 0)
            dW1 = emb_flat.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)
            demb_flat = dh @ W1.T  # (B, 256)
            
            # Reshape and accumulate to pos_emb gradients
            demb = demb_flat.reshape(B, d, EMBED_DIM)  # (B, 16, 16)
            dpos_emb = np.zeros_like(pos_emb)
            for j in range(d):
                np.add.at(dpos_emb[j], x_batch[:, j], demb[:, j, :])
            
            # Adam update
            grads = [dpos_emb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Pack weights: magic, d, EMBED_DIM, HIDDEN_DIM, C
    # Then pos_emb[d][256][EMBED_DIM], W1[inp_dim][HIDDEN_DIM], b1[HIDDEN_DIM], W2[HIDDEN_DIM][C], b2[C]
    magic = 0x504F534D  # 'POSM'
    out = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_DIM, C)
    out += pos_emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Positional MLP for next-character: ./infer weights.bin in.rec N
 * Input: 16 bytes. Each position has private 256×16 embedding. Concat → ReLU(128) → 65 logits → argmax.
 * Weights: magic=0x504F534D, d, E, H, C; float32 pos_emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x504F534D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 16 || H != 128 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *pos_emb = (const float *)(hd + 5);
    const float *W1 = pos_emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * E);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        // Embedding lookup and concat
        for (int j = 0; j < d; j++) {
            const float *e = pos_emb + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, sizeof(float) * E);
        }
        
        // Layer 1: emb_concat @ W1 + b1 → ReLU
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) {
                sum += emb_concat[v] * W1[(long)v * H + u];
            }
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        
        // Layer 2: h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) {
                sum += h[u] * W2[(long)u * C + c];
            }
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