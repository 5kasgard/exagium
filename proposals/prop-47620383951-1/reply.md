```hypothesis
Family: label-cnn (character-level CNN with positional embeddings). It captures local n-gram patterns via multiple kernel sizes and uses positional embeddings to retain order information, which is crucial for fixed-context next-character prediction. The model is trained end-to-end with Adam. It will fail if the embedding dimension or filter counts are too small to model the 65-class distribution, or if the training data is insufficient to learn meaningful filters.
```
```python
"""label-cnn: Character-level CNN with positional embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: Embedding(256->32) + PositionalEmbedding(16->32) -> Conv1D(k=2,3,4,5, 32 filters each, ReLU) -> GlobalMaxPool -> Dense(128->65).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=20.
Weights layout (little-endian):
  magic=0x434E4E31, d, C, E, K, kernel_sizes[K], F
  emb[256*E], pos_emb[d*E]
  for each kernel: conv_w[F*E*k], conv_b[F]
  dense_w[(K*F)*C], dense_b[C]
All floats are float32.
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
EMB_DIM = 32
NUM_FILTERS = 32
KERNEL_SIZES = [2, 3, 4, 5]
BATCH = 64
EPOCHS = 20
LR = 1e-3
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns gradient wrt logits (B, C) and loss scalar."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    grad = probs
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return grad, loss

def im2col(x, k):
    """x: (B, L, E) -> (B, L-k+1, E*k)"""
    B, L, E = x.shape
    out_len = L - k + 1
    cols = np.lib.stride_tricks.as_strided(
        x, shape=(B, out_len, k, E),
        strides=(x.strides[0], x.strides[1], x.strides[1], x.strides[2])
    )
    return cols.reshape(B, out_len, k * E)

def col2im(col, x_shape, k):
    """col: (B, L-k+1, E*k) -> gradient for x (B, L, E)"""
    B, L, E = x_shape
    out_len = L - k + 1
    grad_x = np.zeros(x_shape, dtype=np.float32)
    col_reshaped = col.reshape(B, out_len, k, E)
    for i in range(k):
        grad_x[:, i:i+out_len, :] += col_reshaped[:, :, i, :]
    return grad_x

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]  # 16
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (256, E)
    emb = rng.normal(0, 0.02, (256, EMB_DIM)).astype(np.float32)
    # Positional embedding: (d, E)
    pos_emb = rng.normal(0, 0.02, (d, EMB_DIM)).astype(np.float32)

    # Convolutional layers: for each kernel size k: weight (F, E, k), bias (F)
    conv_w = []
    conv_b = []
    for k in KERNEL_SIZES:
        fan_in = EMB_DIM * k
        w = rng.normal(0, math.sqrt(2.0 / fan_in), (NUM_FILTERS, EMB_DIM, k)).astype(np.float32)
        b = np.zeros(NUM_FILTERS, dtype=np.float32)
        conv_w.append(w)
        conv_b.append(b)

    # Dense layer: input size = K * F, output C
    dense_in = len(KERNEL_SIZES) * NUM_FILTERS
    dense_w = rng.normal(0, math.sqrt(2.0 / dense_in), (dense_in, C)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [emb, pos_emb] + [p for pair in zip(conv_w, conv_b) for p in pair] + [dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[xb] + pos_emb[None, :, :]

            # Convolution + ReLU + GlobalMaxPool for each kernel
            pooled = []
            conv_outs = []  # store for backward: (B, L_out, F)
            conv_pre_relu = []  # pre-activation
            for ki, k in enumerate(KERNEL_SIZES):
                w = conv_w[ki]   # (F, E, k)
                b = conv_b[ki]   # (F,)
                # im2col: (B, L_out, E*k)
                x_col = im2col(x_emb, k)          # (B, L_out, E*k)
                w_flat = w.reshape(NUM_FILTERS, -1).T  # (E*k, F)
                # (B, L_out, E*k) @ (E*k, F) -> (B, L_out, F)
                out = x_col @ w_flat + b
                conv_pre_relu.append(out)
                out_relu = np.maximum(out, 0)
                conv_outs.append(out_relu)
                # Global max pool over time: (B, F)
                pooled.append(out_relu.max(axis=1))

            # Concatenate pooled features: (B, K*F)
            feat = np.concatenate(pooled, axis=1)

            # Dense
            logits = feat @ dense_w + dense_b  # (B, C)

            # Loss and gradient
            grad_logits, loss = softmax_cross_entropy_grad(logits, yb)
            epoch_loss += loss * B
            batches += B

            # Backward
            # Dense
            grad_dense_w = feat.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ dense_w.T  # (B, K*F)

            # Split gradient per kernel
            grad_pooled = np.split(grad_feat, len(KERNEL_SIZES), axis=1)

            # Backprop through pooling and conv
            grad_x_emb = np.zeros_like(x_emb)
            grad_conv_w = []
            grad_conv_b = []
            for ki, k in enumerate(KERNEL_SIZES):
                # Gradient through max pooling: only max positions get gradient
                out_relu = conv_outs[ki]          # (B, L_out, F)
                # Find max indices along time axis (axis=1)
                max_idx = out_relu.argmax(axis=1)  # (B, F)
                grad_pool = grad_pooled[ki]        # (B, F)
                # Scatter gradient to time positions
                grad_out_relu = np.zeros_like(out_relu)
                for f in range(NUM_FILTERS):
                    grad_out_relu[np.arange(B), max_idx[:, f], f] = grad_pool[:, f]

                # ReLU backward
                grad_out = grad_out_relu * (conv_pre_relu[ki] > 0)

                # Conv backward
                x_col = im2col(x_emb, k)          # (B, L_out, E*k)
                w_flat = conv_w[ki].reshape(NUM_FILTERS, -1).T  # (E*k, F)
                grad_w_flat = x_col.transpose(0, 2, 1) @ grad_out  # (B, E*k, F) -> sum over B
                grad_conv_w.append(grad_w_flat.sum(axis=0).T.reshape(NUM_FILTERS, EMB_DIM, k) + L2 * conv_w[ki])
                grad_conv_b.append(grad_out.sum(axis=(0,1)))

                # Gradient wrt x_col
                grad_x_col = grad_out @ w_flat.T   # (B, L_out, E*k)
                # Convert back to x_emb gradient
                grad_x_emb += col2im(grad_x_col, x_emb.shape, k)

            # Embedding and positional embedding gradients
            grad_emb = np.zeros_like(emb)
            # xb is (B, d), grad_x_emb is (B, d, E)
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.reshape(-1, EMB_DIM))
            grad_pos_emb = grad_x_emb.sum(axis=0)

            # Assemble gradients in same order as params
            grads = [grad_emb, grad_pos_emb]
            for gi in range(len(KERNEL_SIZES)):
                grads.append(grad_conv_w[gi])
                grads.append(grad_conv_b[gi])
            grads.append(grad_dense_w)
            grads.append(grad_dense_b)

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

        # print(f"Epoch {epoch+1}/{EPOCHS}, loss={epoch_loss/batches:.4f}", file=sys.stderr)

    # Pack weights
    # header: magic, d, C, E, K, kernel_sizes..., F
    header = struct.pack("<5I", 0x434E4E31, d, C, EMB_DIM, len(KERNEL_SIZES))
    header += struct.pack(f"<{len(KERNEL_SIZES)}I", *KERNEL_SIZES)
    header += struct.pack("<I", NUM_FILTERS)

    # data
    data = bytearray()
    data += emb.astype("<f4").tobytes()
    data += pos_emb.astype("<f4").tobytes()
    for ki in range(len(KERNEL_SIZES)):
        data += conv_w[ki].astype("<f4").tobytes()
        data += conv_b[ki].astype("<f4").tobytes()
    data += dense_w.astype("<f4").tobytes()
    data += dense_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: see train.py.
 * Compiled with gcc -O2 -std=c11 -ffp-contract=off.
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], K = hd[4];
    if (d != 16 || C != 65 || E != 32 || K != 4) { fprintf(stderr, "unexpected dims\n"); return 3; }
    uint32_t *kernel_sizes = hd + 5;
    int F = kernel_sizes[K];
    // pointer after header
    float *p = (float*)(kernel_sizes + K + 1);
    float *emb = p; p += 256 * E;
    float *pos_emb = p; p += d * E;
    float *conv_w[4], *conv_b[4];
    for (int ki = 0; ki < K; ki++) {
        int k = kernel_sizes[ki];
        conv_w[ki] = p; p += F * E * k;
        conv_b[ki] = p; p += F;
    }
    float *dense_w = p; p += (K * F) * C;
    float *dense_b = p; p += C;
    // validate size
    if ((unsigned char*)p - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // buffers
    float x_emb[16][32];          // (d, E)
    float conv_out[16][32];       // max length 15, but we allocate max d
    float pooled[4][32];          // (K, F)
    float feat[128];              // K*F = 128
    float logits[65];
    float temp[15][32];           // temporary for im2col results (max L_out=15, E*k=32*5=160? but we use loops)

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding + positional
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            const float *pe = pos_emb + j * E;
            for (int c = 0; c < E; c++) x_emb[j][c] = e[c] + pe[c];
        }

        // Convolution + ReLU + GlobalMaxPool for each kernel
        int feat_idx = 0;
        for (int ki = 0; ki < K; ki++) {
            int ks = kernel_sizes[ki];
            int L_out = d - ks + 1;
            // initialize pooled to -inf
            for (int f = 0; f < F; f++) pooled[ki][f] = -INFINITY;
            // loops: output position, filter, input channel, kernel offset
            for (int t = 0; t < L_out; t++) {
                for (int f = 0; f < F; f++) {
                    float sum = conv_b[ki][f];
                    for (int c = 0; c < E; c++) {
                        for (int kk = 0; kk < ks; kk++) {
                            sum += x_emb[t + kk][c] * conv_w[ki][((f * E + c) * ks) + kk];
                        }
                    }
                    if (sum < 0) sum = 0; // ReLU
                    if (sum > pooled[ki][f]) pooled[ki][f] = sum;
                }
            }
            // copy to feat
            for (int f = 0; f < F; f++) feat[feat_idx++] = pooled[ki][f];
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < feat_idx; f++) sum += feat[f] * dense_w[f * C + c];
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