```hypothesis
Family: label-conv1d — a tiny 1D convolutional net over per-position byte embeddings.
Why: The 16-byte context is a short sequence; a width-3 conv with 32 filters captures local n-gram
     interactions (like a learned, smoothed n-gram) while max-pooling gives positional invariance.
     This should exceed Kneser-Ney's 0.5157 by modeling richer compositions, yet stay fast (≈15k Ir/item).
Failure: If dev accuracy ≤ 0.50 or inference cost > 30k Ir/item, the design is not competitive.
```

```python
"""label-conv1d: 1D convolution over per-position byte embeddings + max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x434E5631), d, E, F, K, C  (int32 each)
  emb[d][256][E] (float32), conv_w[F][K][E], conv_b[F], lin_w[F][C], lin_b[C]"""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on last 20% of train.in, then frozen)
E, F, K = 8, 32, 3          # embedding dim, filters, kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 15
MAGIC = 0x434E5631           # 'CNV1'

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Embeddings per position: (d, 256, E)
    emb = (rng.normal(0, 0.1, (d, 256, E))).astype(np.float32)
    # Conv weights: (F, K, E)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear: (F, C)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # --- Forward ---
            # Embedding lookup: (B, d, E)
            x_emb = emb[np.arange(d), xb.T].transpose(1, 0, 2)   # (B, d, E)
            # Conv: (B, d-K+1, F)
            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for f in range(F):
                for p in range(d - K + 1):
                    window = x_emb[:, p:p+K, :]                 # (B, K, E)
                    conv_out[:, p, f] = np.sum(window * conv_w[f], axis=(1,2)) + conv_b[f]
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # Max-pool over positions: (B, F)
            pool_out = conv_out.max(axis=1)
            # Linear logits: (B, C)
            logits = pool_out @ lin_w + lin_b
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                                        # dL/dlogits

            # --- Backward ---
            # Linear grads
            d_lin_w = pool_out.T @ probs + L2 * lin_w
            d_lin_b = probs.sum(axis=0)
            # Pool grad: (B, F)
            d_pool = probs @ lin_w.T
            # Conv grad through max-pool (route gradient to max position)
            d_conv = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)                 # (B, F)
            for b in range(B):
                for f in range(F):
                    d_conv[b, max_pos[b, f], f] = d_pool[b, f]
            # ReLU grad
            d_conv[conv_out == 0] = 0.0
            # Conv weight grads
            d_conv_w = np.zeros_like(conv_w)
            d_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for p in range(d - K + 1):
                    d_conv_w[f] += (x_emb[:, p:p+K, :].transpose(1,2,0) @ d_conv[:, p, f]).T  # (K, E)
                d_conv_b[f] = d_conv[:, :, f].sum()
            # Embedding grads
            d_emb = np.zeros_like(emb)
            for f in range(F):
                for p in range(d - K + 1):
                    grad_win = d_conv[:, p, f][:, None, None] * conv_w[f]   # (B, K, E)
                    for k in range(K):
                        pos = p + k
                        np.add.at(d_emb[pos], xb[:, pos], grad_win[:, k, :])

            grads = [d_emb, d_conv_w, d_conv_b, d_lin_w, d_lin_b]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- Pack weights ---
    out = struct.pack("<6i", MAGIC, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 24L
        + 4L * d * 256 * E
        + 4L * F * K * E
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[F];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + conv + ReLU + max-pool (fused)
        for (int f = 0; f < F; f++) pool[f] = -INFINITY;
        for (int p = 0; p <= d - K; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int byte = xi[p + kk];
                    const float *e = emb + ((p + kk) * 256 + byte) * E;
                    const float *w = conv_w + (f * K + kk) * E;
                    for (int e_idx = 0; e_idx < E; e_idx++) sum += e[e_idx] * w[e_idx];
                }
                if (sum < 0) sum = 0.0f;               // ReLU
                if (sum > pool[f]) pool[f] = sum;      // max-pool
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```