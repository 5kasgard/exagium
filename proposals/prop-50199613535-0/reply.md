```hypothesis
We propose a 1D convolutional family "label-conv1d" with shared byte embeddings, a ReLU hidden layer, and max pooling over time. It exploits translation invariance of anomalies (spike, level shift, frequency change) across the 64-sample window, reducing parameters vs. label-linear/MLP. If dev accuracy does not exceed label-linear, the weight sharing may be too restrictive for this task.
```
```python
"""label-conv1d: 1D convolutional classifier with shared embeddings, ReLU hidden layer, and max pooling.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x434E5631, int32 d,E,K,H,C; float32 embedding[256][E], W1[H][K*E], b1[H], W2[C][H], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning on validation split)
E = 8        # embedding dimension
K = 3        # kernel size
H = 16       # hidden units
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (H, K * E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n_pos = d - K + 1  # number of convolution positions

    def forward(X_batch, training=True):
        """X_batch: (B, d) uint8 -> returns scores_max (B, C) and cache for backward."""
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        emb_batch = emb[X_batch]
        # Extract windows: (B, n_pos, K*E)
        windows = np.lib.stride_tricks.sliding_window_view(emb_batch, (K, E), axis=(1, 2))
        windows = windows.reshape(B, n_pos, K * E)
        # Hidden layer: (B, n_pos, H)
        hidden_pre = windows @ W1.T + b1
        hidden = np.maximum(hidden_pre, 0)
        # Output layer: (B, n_pos, C)
        scores = hidden @ W2.T + b2
        # Max pooling over positions: (B, C)
        scores_max = scores.max(axis=1)
        if training:
            cache = (emb_batch, windows, hidden_pre, hidden, scores)
            return scores_max, cache
        return scores_max, None

    def backward(cache, y_batch, probs):
        """Compute gradients for all parameters."""
        B = y_batch.shape[0]
        emb_batch, windows, hidden_pre, hidden, scores = cache
        # Gradient of loss w.r.t. scores_max: (B, C)
        d_scores_max = probs.copy()
        d_scores_max[np.arange(B), y_batch] -= 1.0
        d_scores_max /= B

        # Backprop through max pooling: (B, n_pos, C)
        d_scores = np.zeros_like(scores)
        max_idx = scores.argmax(axis=1)  # (B, C)
        for c in range(C):
            d_scores[np.arange(B), max_idx[:, c], c] = d_scores_max[:, c]

        # Backprop through output layer
        # dW2 = d_scores^T @ hidden  -> (C, H)
        dW2 = d_scores.transpose(0, 2, 1).reshape(B * n_pos, C).T @ hidden.reshape(B * n_pos, H)
        db2 = d_scores.sum(axis=(0, 1))

        # d_hidden = d_scores @ W2  -> (B, n_pos, H)
        d_hidden = d_scores @ W2
        # ReLU gradient
        d_hidden_pre = d_hidden * (hidden_pre > 0)

        # Backprop through hidden layer
        # dW1 = d_hidden_pre^T @ windows  -> (H, K*E)
        dW1 = d_hidden_pre.transpose(0, 2, 1).reshape(B * n_pos, H).T @ windows.reshape(B * n_pos, K * E)
        db1 = d_hidden_pre.sum(axis=(0, 1))

        # d_windows = d_hidden_pre @ W1  -> (B, n_pos, K*E)
        d_windows = d_hidden_pre @ W1

        # Backprop through embedding (accumulate gradients for each byte)
        # d_windows is (B, n_pos, K*E), need to reshape to (B, n_pos, K, E) and scatter to emb_batch positions
        d_windows_reshaped = d_windows.reshape(B, n_pos, K, E)
        d_emb = np.zeros_like(emb)
        # For each position in the window, add gradient to corresponding byte index
        for k in range(K):
            # byte indices for this offset: X_batch[:, k:k+n_pos] -> (B, n_pos)
            byte_idx = X_batch[:, k:k + n_pos]
            # gradient for this offset: d_windows_reshaped[:, :, k, :] -> (B, n_pos, E)
            grad_k = d_windows_reshaped[:, :, k, :]
            # Accumulate using advanced indexing
            np.add.at(d_emb, byte_idx, grad_k)

        # L2 regularization gradients
        dW2 += L2 * W2
        dW1 += L2 * W1
        # No L2 on biases and embeddings (optional, but we skip for simplicity)

        return [d_emb, dW1, db1, dW2, db2]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch, y_batch = X[idx], y[idx]
            scores_max, cache = forward(X_batch, training=True)
            # Softmax
            scores_max -= scores_max.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grads = backward(cache, y_batch, probs)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<6i", magic, d, E, K, H, C)
    # Flatten arrays in order: emb, W1, b1, W2, b2 (all float32 little-endian)
    body = (
        emb.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index 0 or 1). */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], H = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || K <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int n_pos = d - K + 1;
    long expected_floats = 256L * E + H * K * E + H + C * H + C;
    if (nw != 24 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + 256L * E;
    const float *b1 = W1 + H * K * E;
    const float *W2 = b1 + H;
    const float *b2 = W2 + C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *window_emb = malloc(sizeof(float) * K * E);
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    float *max_scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize max_scores to -inf
        for (int c = 0; c < C; c++) max_scores[c] = -INFINITY;

        for (int p = 0; p < n_pos; p++) {
            // Build window embedding: concatenate embeddings for xi[p] .. xi[p+K-1]
            for (int kk = 0; kk < K; kk++) {
                const float *e = emb + (size_t)xi[p + kk] * E;
                memcpy(window_emb + kk * E, e, sizeof(float) * E);
            }
            // Hidden layer: hidden = ReLU(window_emb * W1^T + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                const float *w = W1 + (size_t)h * K * E;
                for (int ww = 0; ww < K * E; ww++) sum += window_emb[ww] * w[ww];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // Output layer: scores = hidden * W2^T + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                const float *w = W2 + (size_t)c * H;
                for (int h = 0; h < H; h++) sum += hidden[h] * w[h];
                scores[c] = sum;
                if (scores[c] > max_scores[c]) max_scores[c] = scores[c];
            }
        }
        // Argmax over classes
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (max_scores[c] > max_scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```