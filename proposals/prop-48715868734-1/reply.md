```hypothesis
Family: label-fm (factorization machine with one hidden layer). 
Character-level language modeling benefits from pairwise interactions between context positions (e.g., "th" -> 'e'). A factorization machine captures all pairwise interactions via low-rank embeddings, while a hidden layer adds non-linearity. This should exceed the interpolated Kneser-Ney baseline (0.5157) by learning distributed representations of byte n-grams. If dev accuracy does not surpass 0.5157, the approach fails to improve on classic n-gram smoothing.
```

```python
"""label-fm: Factorization Machine with one hidden layer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: 16 fields (positions), 256 values each -> embeddings (D=8).
FM pairwise interaction: 0.5*( (sum e)^2 - sum e^2 ) -> vector size D.
Hidden layer: ReLU(D -> H=32). Output: linear(H -> C=65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout: magic(0x464D3130), d, V, D, H, C; then float32 arrays:
E[d*V*D], L[d*V], W1[D*H], b1[H], W2[H*C], b2[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
D = 8          # embedding dimension
H = 32         # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    V = 256                             # byte values
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    E = (rng.normal(0, 0.01, (d, V, D))).astype(np.float32)   # embeddings
    L = np.zeros((d, V), dtype=np.float32)                     # linear weights
    W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [E, L, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup per field
            emb = np.zeros((B, d, D), dtype=np.float32)
            lin = np.zeros((B, d), dtype=np.float32)
            for j in range(d):
                emb[:, j, :] = E[j, xb[:, j], :]
                lin[:, j] = L[j, xb[:, j]]
            sum_e = emb.sum(axis=1)                 # (B, D)
            sum_sq = (emb * emb).sum(axis=1)        # (B, D)
            fm = 0.5 * (sum_e * sum_e - sum_sq)     # (B, D)
            lin_sum = lin.sum(axis=1, keepdims=True)  # (B, 1)  -- not used in hidden, but we keep for possible linear term
            # Hidden layer
            hidden_pre = fm @ W1 + b1               # (B, H)
            hidden = np.maximum(hidden_pre, 0)
            # Output
            logits = hidden @ W2 + b2               # (B, C)
            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient on logits
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backprop
            # Output layer
            grad_W2 = hidden.T @ grad_logits        # (H, C)
            grad_b2 = grad_logits.sum(axis=0)       # (C,)
            grad_hidden = grad_logits @ W2.T        # (B, H)
            # ReLU
            grad_hidden_pre = grad_hidden * (hidden_pre > 0)
            # Hidden layer
            grad_W1 = fm.T @ grad_hidden_pre        # (D, H)
            grad_b1 = grad_hidden_pre.sum(axis=0)   # (H,)
            grad_fm = grad_hidden_pre @ W1.T        # (B, D)
            # FM layer: fm = 0.5*(sum_e^2 - sum_sq)
            # d fm / d sum_e = sum_e; d fm / d sum_sq = -0.5
            grad_sum_e = grad_fm * sum_e
            grad_sum_sq = grad_fm * (-0.5)
            # sum_e = sum_j emb_j; sum_sq = sum_j emb_j^2
            grad_emb = np.zeros((B, d, D), dtype=np.float32)
            for j in range(d):
                grad_emb[:, j, :] = grad_sum_e + 2.0 * emb[:, j, :] * grad_sum_sq[:, None]  # broadcast
            # Embedding and linear gradients
            grad_E = np.zeros_like(E)
            grad_L = np.zeros_like(L)
            for j in range(d):
                # scatter-add grad_emb[:, j, :] into grad_E[j, xb[:, j], :]
                np.add.at(grad_E[j], xb[:, j], grad_emb[:, j, :])
                np.add.at(grad_L[j], xb[:, j], 0.0)  # linear term not used in loss, so zero

            # L2 regularization gradients (on weights, not biases)
            grad_E += L2 * E
            grad_L += L2 * L
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2

            # Adam update
            t += 1
            grads = [grad_E, grad_L, grad_W1, grad_b1, grad_W2, grad_b2]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x464D3130  # 'FM10'
    header = struct.pack("<6i", magic, d, V, D, H, C)
    # Flatten arrays in order: E, L, W1, b1, W2, b2
    # Ensure C-contiguous and little-endian float32
    E_flat = E.reshape(-1).astype("<f4")
    L_flat = L.reshape(-1).astype("<f4")
    W1_flat = W1.reshape(-1).astype("<f4")
    b1_flat = b1.astype("<f4")
    W2_flat = W2.reshape(-1).astype("<f4")
    b2_flat = b2.astype("<f4")
    out = header + E_flat.tobytes() + L_flat.tobytes() + W1_flat.tobytes() + b1_flat.tobytes() + W2_flat.tobytes() + b2_flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Factorization Machine with one hidden layer. Input: 16 bytes. Output: 1 byte class.
 * Weights format: magic(0x464D3130), d, V, D, H, C (int32); then float32 arrays:
 * E[d*V*D], L[d*V], W1[D*H], b1[H], W2[H*C], b2[C]. All little-endian. */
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
    if (nw < 24 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], D = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 256 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 24
        + 4L * d * V * D      // E
        + 4L * d * V          // L
        + 4L * D * H          // W1
        + 4L * H              // b1
        + 4L * H * C          // W2
        + 4L * C;             // b2
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 6);
    const float *L = E + (long)d * V * D;
    const float *W1 = L + (long)d * V;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate buffers
    float *sum_e = malloc(sizeof(float) * D);
    float *sum_sq = malloc(sizeof(float) * D);
    float *fm = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    if (!sum_e || !sum_sq || !fm || !hidden || !scores) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize
        for (int d_ = 0; d_ < D; d_++) { sum_e[d_] = 0.0f; sum_sq[d_] = 0.0f; }

        // Accumulate embeddings
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = E + ((long)j * V + v) * D;
            for (int d_ = 0; d_ < D; d_++) {
                float val = e[d_];
                sum_e[d_] += val;
                sum_sq[d_] += val * val;
            }
        }

        // FM interaction
        for (int d_ = 0; d_ < D; d_++) {
            fm[d_] = 0.5f * (sum_e[d_] * sum_e[d_] - sum_sq[d_]);
        }

        // Hidden layer: ReLU(fm * W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int d_ = 0; d_ < D; d_++) {
                acc += fm[d_] * W1[(long)d_ * H + h];
            }
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) {
                acc += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(sum_e); free(sum_sq); free(fm); free(hidden); free(scores);
    if (x) free(x);
    free(hd);
    return 0;
}
```