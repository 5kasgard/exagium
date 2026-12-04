```hypothesis
Family: label-embmlp (per-position character embeddings + one hidden ReLU layer).
Why: Character-level language modeling benefits from distributed representations that capture similarity between characters (e.g., vowels, punctuation). Summing per-position embeddings preserves positional information while drastically reducing parameters compared to one-hot linear models. A single hidden layer adds non-linearity to model interactions. This should surpass Kneser-Ney's fixed n-gram statistics on dev accuracy.
Failure signal: Dev accuracy ≤ 0.5157 (label-kn's score) or inference cost > 2× label-linear.
```

```python
"""label-embmlp: per-position character embeddings summed, one ReLU hidden layer, linear output.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  int32 magic=0x454D424D, d=16, D=32, H=64, C=65
  float32 emb[d][256][D]   (16*256*32)
  float32 W1[D][H]         (32*64)
  float32 b1[H]            (64)
  float32 W2[H][C]         (64*65)
  float32 b2[C]            (65)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
D = 32          # embedding dimension
H = 64          # hidden units
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
CLIP = 1.0      # gradient clipping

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
    # Embeddings: per position, 256 x D
    emb = rng.normal(0, 1/math.sqrt(D), size=(d, 256, D)).astype(np.float32)
    # Hidden layer
    W1 = rng.normal(0, math.sqrt(2.0/D), size=(D, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer
    W2 = rng.normal(0, math.sqrt(2.0/H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward: sum embeddings
            # emb_sum[b, k] = sum_j emb[j, xb[b,j], k]
            emb_sum = np.zeros((B, D), np.float32)
            for j in range(d):
                emb_sum += emb[j, xb[:, j]]

            # Hidden
            h_pre = emb_sum @ W1 + b1
            h = np.maximum(h_pre, 0)

            # Logits
            logits = h @ W2 + b2

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # Backprop
            grad_W2 = h.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_h = probs @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = emb_sum.T @ grad_h
            grad_b1 = grad_h.sum(axis=0)

            # Gradient for embeddings: for each position j, add grad_emb_sum to emb[j, xb[:,j]]
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # grad_emb_sum is (B, D) = grad_h @ W1.T
                # but we can accumulate per position
                # Actually grad_emb_sum = grad_h @ W1.T  (B, D)
                # We'll compute once
                pass
            grad_emb_sum = grad_h @ W1.T
            for j in range(d):
                # scatter-add: for each batch, add grad_emb_sum[b] to grad_emb[j, xb[b,j]]
                np.add.at(grad_emb[j], xb[:, j], grad_emb_sum)

            # L2 regularization
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grad_emb += L2 * emb

            # Gradient clipping
            all_grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            total_norm = math.sqrt(sum(np.sum(g*g) for g in all_grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in all_grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, all_grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x454D424D  # 'M','B','M','E' in little-endian
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0-64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424D, d=16, D=32, H=64, C=65
 *   float emb[d][256][D]
 *   float W1[D][H], b1[H]
 *   float W2[H][C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20
        + (long)d * 256 * D * 4
        + (long)D * H * 4 + (long)H * 4
        + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * D);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // emb_sum = 0
        for (int kk = 0; kk < D; kk++) emb_sum[kk] = 0.0f;
        // sum embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int kk = 0; kk < D; kk++) emb_sum[kk] += e[kk];
        }
        // hidden layer: h = relu(emb_sum @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int kk = 0; kk < D; kk++) sum += emb_sum[kk] * W1[(long)kk * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```