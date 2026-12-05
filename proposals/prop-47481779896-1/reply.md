```hypothesis
Family: label-mlp (multi-layer perceptron with position-wise embeddings and multiple hidden layers).
Why: Character-level language modeling benefits from distributed representations and non-linear interactions between context positions. A deeper MLP can capture longer-range dependencies and complex patterns better than linear models or shallow MLPs, while remaining fast at inference due to precomputed embedding lookups and small hidden size.
Failure indication: If dev accuracy is not significantly above label-gbdt (0.3923) or close to label-kn (0.5157), or if inference cost exceeds 50k Ir/item, the model is not effective enough.
```

```python
"""label-mlp: Multi-layer perceptron with position-wise embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position one-hot -> linear (precomputed as T) -> L hidden ReLU layers of size H -> linear output.
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50.
Weights format: magic 0x4D4C5031, d, L, H, C; float32 T[d][256][W], b1[W]; then for each hidden layer: W[H][H], b[H]; finally W_out[H][C], b_out[C] (W=H if H>0 else C)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
H = 128          # hidden size
L = 2            # number of hidden layers
MAGIC = 0x4D4C5031  # "MLP1"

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
    # Load data
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # Build per-position one-hot encodings (only observed values)
    rng = np.random.default_rng(SEED)
    enc = []          # list of (unique_vals, onehot_matrix_256xU)
    offsets = []      # start index in concatenated one-hot vector
    total_dim = 0
    for j in range(d):
        vals = np.unique(X[:, j])
        U = len(vals)
        E = np.zeros((256, U), dtype=np.float32)
        E[vals, np.arange(U)] = 1.0
        enc.append((vals, E))
        offsets.append(total_dim)
        total_dim += U

    # Concatenated one-hot design matrix Z (n x total_dim)
    Z = np.empty((n, total_dim), dtype=np.float32)
    for j, (vals, E) in enumerate(enc):
        off = offsets[j]
        Z[:, off:off+len(vals)] = E[X[:, j]]

    # Initialize parameters
    W1 = (rng.uniform(-1, 1, (total_dim, H)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    params = [W1, b1]
    param_shapes = [(total_dim, H), (H,)]
    # Hidden layers
    for _ in range(L - 1):
        W = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        b = np.zeros(H, dtype=np.float32)
        params.extend([W, b])
        param_shapes.extend([(H, H), (H,)])
    # Output layer
    W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)
    params.extend([W_out, b_out])
    param_shapes.extend([(H, C), (C,)])

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_cross_entropy_grad(logits, y_idx):
        """Return gradient of loss w.r.t logits (n x C)."""
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_batch = Z[idx]
            y_batch = y[idx]

            # Forward pass
            acts = [z_batch]
            # Layer 1
            a1 = z_batch @ W1 + b1
            if H > 0:
                h = np.maximum(a1, 0)
                acts.append(h)
                # Hidden layers
                for li in range(L - 1):
                    W_h = params[2 + 2*li]
                    b_h = params[2 + 2*li + 1]
                    a = h @ W_h + b_h
                    h = np.maximum(a, 0)
                    acts.append(h)
                # Output layer
                logits = h @ W_out + b_out
            else:
                logits = a1

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, y_batch).astype(np.float32)

            # Backward pass
            grads = [None] * len(params)
            if H > 0:
                # Output layer
                grads[-2] = acts[-1].T @ dlogits + L2 * W_out
                grads[-1] = dlogits.sum(axis=0)
                dh = dlogits @ W_out.T
                # Hidden layers (reverse)
                for li in range(L - 2, -1, -1):
                    h_prev = acts[1 + li]
                    h_curr = acts[2 + li]
                    W_h = params[2 + 2*li]
                    d_relu = dh * (h_curr > 0)
                    grads[2 + 2*li] = h_prev.T @ d_relu + L2 * W_h
                    grads[2 + 2*li + 1] = d_relu.sum(axis=0)
                    dh = d_relu @ W_h.T
                # First layer
                d_relu = dh * (acts[1] > 0)
                grads[0] = acts[0].T @ d_relu + L2 * W1
                grads[1] = d_relu.sum(axis=0)
            else:
                # Linear model
                grads[0] = acts[0].T @ dlogits + L2 * W1
                grads[1] = dlogits.sum(axis=0)

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Prepare inference weights: precompute T = E_j @ W1_part for each position
    W = H if H > 0 else C
    T_list = []
    for j, (vals, E) in enumerate(enc):
        off = offsets[j]
        W1_part = W1[off:off+len(vals)] if H > 0 else W1[off:off+len(vals)]
        T_j = E @ W1_part  # (256, W)
        T_list.append(T_j)
    T_stack = np.stack(T_list, axis=0).astype(np.float32)  # (d, 256, W)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        # Header: magic, d, L, H, C
        f.write(struct.pack("<5i", MAGIC, d, L, H, C))
        # T
        f.write(T_stack.tobytes())
        # b1
        f.write(b1.astype(np.float32).tobytes())
        if H > 0:
            # Hidden layers
            for li in range(L - 1):
                W_h = params[2 + 2*li]
                b_h = params[2 + 2*li + 1]
                f.write(W_h.astype(np.float32).tobytes())
                f.write(b_h.astype(np.float32).tobytes())
            # Output layer
            f.write(W_out.astype(np.float32).tobytes())
            f.write(b_out.astype(np.float32).tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte class index.
 * Weights format: magic 0x4D4C5031, d, L, H, C; float32 T[d][256][W], b1[W];
 *   if H>0: for each hidden layer: W[H][H], b[H]; then W_out[H][C], b_out[C].
 *   (W = H if H>0 else C). All arrays row-major. */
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
    if (nw < 20 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], L = hd[2], H = hd[3], C = hd[4];
    int W = H ? H : C;
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }

    // Expected size: header(20) + T(d*256*W*4) + b1(W*4)
    long expected = 20 + (long)d * 256 * W * 4 + (long)W * 4;
    if (H) {
        for (int i = 0; i < L - 1; i++) expected += (long)H * H * 4 + (long)H * 4;
        expected += (long)H * C * 4 + (long)C * 4;
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * W;
    const float *W_hid = b1 + W;
    const float *b_hid = W_hid;
    const float *W_out = NULL, *b_out = NULL;
    if (H) {
        // Advance past hidden layers
        for (int i = 0; i < L - 1; i++) {
            W_hid = b_hid + H;
            b_hid = W_hid + (long)H * H;
        }
        W_out = b_hid;
        b_out = W_out + (long)H * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *scratch = H ? malloc(sizeof(float) * H) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: acc = b1 + sum_j T[j][xi[j]]
        memcpy(acc, b1, W * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        if (H) {
            // ReLU
            for (int w = 0; w < W; w++) if (acc[w] < 0.0f) acc[w] = 0.0f;
            const float *W_ptr = W_hid;
            const float *b_ptr = b_hid;
            // Hidden layers
            for (int li = 0; li < L - 1; li++) {
                // scratch = acc @ W_ptr + b_ptr
                for (int c = 0; c < H; c++) scratch[c] = b_ptr[c];
                for (int u = 0; u < H; u++) {
                    float a = acc[u];
                    if (a == 0.0f) continue;
                    const float *row = W_ptr + (long)u * H;
                    for (int c = 0; c < H; c++) scratch[c] += a * row[c];
                }
                // ReLU and swap
                for (int c = 0; c < H; c++) {
                    acc[c] = scratch[c] > 0.0f ? scratch[c] : 0.0f;
                }
                W_ptr = b_ptr + H;
                b_ptr = W_ptr + (long)H * H;
            }
            // Output layer: acc (size H) @ W_out + b_out -> scratch (size C)
            for (int c = 0; c < C; c++) scratch[c] = b_out[c];
            for (int u = 0; u < H; u++) {
                float a = acc[u];
                if (a == 0.0f) continue;
                const float *row = W_out + (long)u * C;
                for (int c = 0; c < C; c++) scratch[c] += a * row[c];
            }
            // Argmax on scratch
            unsigned char best = 0;
            for (int c = 1; c < C; c++) if (scratch[c] > scratch[best]) best = (unsigned char)c;
            put_rec(stdout, &best, 1);
        } else {
            // Linear: acc already has logits
            unsigned char best = 0;
            for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
            put_rec(stdout, &best, 1);
        }
    }
    return 0;
}
```