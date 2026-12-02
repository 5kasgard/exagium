```hypothesis
Family: label-cnn — a tiny 1D convolutional network over learned byte embeddings.
Why: The 16-byte context is a short sequence; a CNN with kernel size 3 captures local n-gram patterns
     (like a learned, position-invariant n-gram) while the embedding layer shares statistics across
     the 256 byte values. With ~8k parameters it is far smaller than the MLP baselines but richer
     than linear models, and inference is a few thousand FLOPs — competitive with label-linear speed.
Failure signal: If dev accuracy ≤ 0.40 (below label-gbdt) or inference cost > 2× label-linear,
                the CNN's inductive bias does not help enough for this tiny context.
```

```python
"""label-cnn: 1D CNN over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Architecture: embed(256→16) → conv1d(16 ch, kernel 3, 32 filters, ReLU) → global max pool → linear(32→65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(30, ceil(300000/n)). Tuning: last 20% of train.in.
Weights file: magic 0x434E4E31, d=16, K=3, F=32, C=65; then float32 arrays in order:
  emb[256*d], W_conv[d*K*F], b_conv[F], W_fc[F*C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameters (chosen a priori; no tuning split search to keep train.py simple and fast)
D, K, F = 16, 3, 32          # embedding dim, kernel size, num filters
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 300000, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng):
    # embeddings: 256 x D
    emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv weights: D x K x F  (stored as flat [D*K*F])
    W_conv = (rng.uniform(-1, 1, (D, K, F)) * math.sqrt(6.0 / (D * K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # fc: F -> C
    C = 65
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    return emb, W_conv, b_conv, W_fc, b_fc


def forward(X, emb, W_conv, b_conv, W_fc, b_fc):
    """X: (N, 16) uint8. Returns logits (N, C)."""
    N = X.shape[0]
    # Embedding lookup: (N, 16, D)
    E = emb[X]                       # (N, 16, D)
    # Conv1d: valid padding, stride 1 -> output length 14
    # We implement as im2col + matmul for simplicity (small sizes)
    # im2col: (N, 14, D*K)
    col = np.lib.stride_tricks.sliding_window_view(E, (K, D), axis=(1, 2))  # (N, 14, 1, K, D)
    col = col.reshape(N, 14, D * K)                                           # (N, 14, D*K)
    # W_conv_flat: (D*K, F)
    W_conv_flat = W_conv.reshape(D * K, F)
    # Conv output: (N, 14, F)
    H = col @ W_conv_flat + b_conv
    H = np.maximum(H, 0.0)               # ReLU
    # Global max pool over time: (N, F)
    pooled = H.max(axis=1)
    # Linear
    logits = pooled @ W_fc + b_fc
    return logits, H, col, pooled


def backward(X, y, logits, H, col, pooled, emb, W_conv, b_conv, W_fc, b_fc):
    N = X.shape[0]
    C = 65
    # Softmax + cross-entropy gradient
    P = np.exp(logits - logits.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(N), y] -= 1.0
    P /= N                                 # (N, C)

    # fc grads
    grad_W_fc = pooled.T @ P               # (F, C)
    grad_b_fc = P.sum(axis=0)              # (C,)

    # pooled grad
    grad_pooled = P @ W_fc.T               # (N, F)

    # max pool grad: route to max positions
    grad_H = np.zeros_like(H)              # (N, 14, F)
    max_idx = H.argmax(axis=1)             # (N, F)
    for f in range(F):
        grad_H[np.arange(N), max_idx[:, f], f] = grad_pooled[:, f]

    # ReLU grad
    grad_H *= (H > 0)

    # conv grads
    grad_W_conv_flat = col.transpose(0, 2, 1).reshape(-1, F).T @ grad_H.reshape(N * 14, F)  # Wrong shape logic

    # Let's do it carefully:
    # col: (N, 14, D*K)
    # grad_H: (N, 14, F)
    # grad_W_conv_flat = col^T @ grad_H  -> (D*K, F)
    grad_W_conv_flat = np.einsum('nik,nif->kf', col, grad_H)   # (D*K, F)
    grad_b_conv = grad_H.sum(axis=(0, 1))                       # (F,)

    # col grad for embedding
    grad_col = grad_H @ W_conv_flat.T                          # (N, 14, D*K)

    # Now grad_col goes back to embedding via im2col transpose (sliding window view)
    # We need to accumulate gradients for each position in the 16-length sequence.
    grad_E = np.zeros_like(emb[X])                             # (N, 16, D)
    # grad_col is (N, 14, D*K). Reshape to (N, 14, K, D)
    grad_col_reshaped = grad_col.reshape(N, 14, K, D)
    # For each window position t in 0..13, add grad_col[:, t, k, :] to grad_E[:, t+k, :]
    for t in range(14):
        grad_E[:, t:t+K, :] += grad_col_reshaped[:, t, :, :]

    # Embedding grad: aggregate over batch and positions
    grad_emb = np.zeros_like(emb)
    np.add.at(grad_emb, X, grad_E)

    return grad_emb, grad_W_conv_flat.reshape(D, K, F), grad_b_conv, grad_W_fc, grad_b_fc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65

    # Split: last 20% for tuning (validation), first 80% for training
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    emb, W_conv, b_conv, W_fc, b_fc = init_params(rng)

    # Adam state
    params = [emb, W_conv, b_conv, W_fc, b_fc]
    shapes = [p.shape for p in params]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0

    best_val_acc = -1.0
    best_params = None

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
    for epoch in range(epochs):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]

            logits, H, col, pooled = forward(Xb, emb, W_conv, b_conv, W_fc, b_fc)
            grads = backward(Xb, yb, logits, H, col, pooled, emb, W_conv, b_conv, W_fc, b_fc)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) + LR * L2 * p

        # Validation accuracy
        val_logits, *_ = forward(X_val, emb, W_conv, b_conv, W_fc, b_fc)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Use best params
    emb, W_conv, b_conv, W_fc, b_fc = best_params

    # Pack weights: magic, d, K, F, C
    out = struct.pack("<5i", 0x434E4E31, D, K, F, C)
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=16, K=3, F=32, C=65
 *   float32 emb[256*d]
 *   float32 W_conv[d*K*F]   (layout: [d][K][F] flattened in that order)
 *   float32 b_conv[F]
 *   float32 W_fc[F*C]
 *   float32 b_fc[C] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 16 || K != 3 || F != 32 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 +
        256L * d * 4 +
        (long)d * K * F * 4 +
        (long)F * 4 +
        (long)F * C * 4 +
        (long)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_conv = emb + 256 * d;
    const float *b_conv = W_conv + (long)d * K * F;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers (stack-allocated, small)
    float E[16][16];          // embedded sequence
    float H[14][32];          // conv output (14 positions, 32 filters)
    float pooled[32];         // max over time
    float logits[65];         // final scores

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Embedding lookup
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * d;
            for (int j = 0; j < d; j++) E[t][j] = e[j];
        }

        // Conv1d (valid, stride 1) + ReLU
        for (int t = 0; t < 14; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    for (int j = 0; j < d; j++) {
                        sum += E[t + kk][j] * W_conv[(j * K + kk) * F + f];
                    }
                }
                H[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float m = H[0][f];
            for (int t = 1; t < 14; t++) if (H[t][f] > m) m = H[t][f];
            pooled[f] = m;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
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