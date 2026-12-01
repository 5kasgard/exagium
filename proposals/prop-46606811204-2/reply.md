```hypothesis
We propose label-rnn, a small Elman RNN with shared byte embeddings that processes the 16-byte context sequentially. Unlike the linear model, it captures sequential dependencies and shares statistical strength across positions via a recurrent hidden state. With hidden size 64 and embedding size 64, it has ~50k parameters (far fewer than the linear model's ~266k) and should model non-linear temporal patterns in character sequences. If it fails to beat label-linear (0.3375), it suggests the task lacks exploitable sequential structure at this context length or the RNN capacity is insufficient.
```
```python
"""label-rnn: small Elman RNN with shared embeddings for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen a priori; could be tuned on last 20% of train.in)
SEED = 1
H = 64          # hidden size
E = 64          # embedding size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
CLIP = 5.0      # gradient clipping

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
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # W_xh: H x E
    W_xh = (rng.normal(0, math.sqrt(2.0 / (E + H)), (H, E))).astype(np.float32)
    # W_hh: H x H
    W_hh = (rng.normal(0, math.sqrt(2.0 / (H + H)), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # Output: H x C
    W_hy = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = len(idx)

            # Forward pass (store hidden states for BPTT)
            h = np.zeros((B, d + 1, H), np.float32)  # h[:,0] = 0
            x_emb = emb[xb]            # (B, d, E)
            for step in range(d):
                # h_t = tanh( x_emb[:,step] @ W_xh.T + h[:,step] @ W_hh.T + b_h )
                h[:, step + 1] = np.tanh(
                    x_emb[:, step] @ W_xh.T + h[:, step] @ W_hh.T + b_h
                )
            logits = h[:, -1] @ W_hy.T + b_y          # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                     # (B, C)

            # Backward pass
            grad_W_hy = h[:, -1].T @ grad_logits        # (H, C)
            grad_b_y = grad_logits.sum(axis=0)          # (C,)
            grad_h_next = grad_logits @ W_hy            # (B, H)

            grad_W_xh = np.zeros_like(W_xh)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h = np.zeros_like(b_h)
            grad_emb = np.zeros_like(emb)

            for step in reversed(range(d)):
                # tanh derivative
                dh = grad_h_next * (1 - h[:, step + 1] ** 2)   # (B, H)
                # Accumulate gradients for W_hh, b_h
                grad_W_hh += h[:, step].T @ dh
                grad_b_h += dh.sum(axis=0)
                # Gradient for W_xh and embedding
                grad_W_xh += x_emb[:, step].T @ dh
                # Embedding gradient: scatter-add
                np.add.at(grad_emb, xb[:, step], dh @ W_xh)
                # Propagate to previous hidden
                grad_h_next = dh @ W_hh

            # Add L2 regularization gradients
            grad_W_xh += L2 * W_xh
            grad_W_hh += L2 * W_hh
            grad_W_hy += L2 * W_hy
            grad_emb += L2 * emb
            # No L2 on biases

            grads = [grad_emb, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]

            # Gradient clipping (global norm)
            global_norm = math.sqrt(sum(np.sum(g * g) for g in grads))
            if global_norm > CLIP:
                scale = CLIP / global_norm
                grads = [g * scale for g in grads]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights for inference
    # Header: magic, d, H, C, E
    magic = 0x524E4E31  # 'RNN1' in little-endian bytes
    header = struct.pack("<5i", magic, d, H, C, E)
    # Order: emb (256*E), W_xh (H*E), W_hh (H*H), b_h (H), W_hy (H*C), b_y (C)
    weight_bytes = (
        emb.astype("<f4").tobytes() +
        W_xh.astype("<f4").tobytes() +
        W_hh.astype("<f4").tobytes() +
        b_h.astype("<f4").tobytes() +
        W_hy.astype("<f4").tobytes() +
        b_y.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + weight_bytes)

if __name__ == "__main__":
    main()
```
```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index.
 * Weights format: int32 magic, d, H, C, E; then float32 arrays:
 *   emb[256*E], W_xh[H*E], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C] */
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (d != 16 || C != 65 || H <= 0 || E <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    // Expected weight size in bytes
    long expected = 20 +
        4L * (256 * E + H * E + H * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_xh = emb + 256 * E;
    const float *W_hh = W_xh + H * E;
    const float *b_h  = W_hh + H * H;
    const float *W_hy = b_h + H;
    const float *b_y  = W_hy + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden state to zero
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // h_new = tanh( W_xh * e + W_hh * h + b_h )
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                // W_xh[j] dot e
                const float *wxh = W_xh + j * E;
                for (int k2 = 0; k2 < E; k2++) sum += wxh[k2] * e[k2];
                // W_hh[j] dot h
                const float *whh = W_hh + j * H;
                for (int k2 = 0; k2 < H; k2++) sum += whh[k2] * h[k2];
                h_new[j] = tanhf(sum);
            }
            // swap
            float *tmp = h; h = h_new; h_new = tmp;
        }

        // logits = W_hy * h + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            const float *why = W_hy + c * H;  // W_hy is H x C stored row-major? In train we did W_hy (H, C). Inference: logits = h @ W_hy.T + b_y, so we need column c of W_hy.
            // Actually in train: logits = h @ W_hy.T + b_y, where W_hy shape (H, C). So W_hy is stored row-major: row j has C elements for class 0..C-1.
            // To compute logits[c] = sum_j h[j] * W_hy[j, c]. So we need to access W_hy[j * C + c].
            // Let's fix: W_hy is H rows, C columns. So element (j,c) at index j*C + c.
            // We'll recompute:
        }
        // Recompute logits correctly:
        for (int c = 0; c < C; c++) logits[c] = b_y[c];
        for (int j = 0; j < H; j++) {
            float hj = h[j];
            const float *why = W_hy + j * C;
            for (int c = 0; c < C; c++) logits[c] += hj * why[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```