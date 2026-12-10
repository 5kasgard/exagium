```hypothesis
The label-char-cnn family uses a shallow 1D CNN over learned byte embeddings to capture local n-gram statistics
and their non-linear combinations, which are known to be strong signals in character-level language modeling.
It should beat Kneser-Ney by learning distributed representations that generalize better on sparse n-grams.
If dev accuracy does not exceed 0.5157, the model lacks capacity or overfits the small training set.
```

```python
"""label-char-cnn: 1D CNN over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embedding(256->32), conv1d widths [2,3,4,5] with 64 filters each, ReLU, max-over-time pooling,
linear(256->65). Adam lr=1e-3, L2=1e-4, batch=64, epochs=20.
Weights format: magic 0x434E4E31, uint32 D, num_widths, widths[4], F, C;
float32 embedding[256*D], then per width: conv_w[F*D*w], conv_b[F];
finally linear_w[total_filters*C], linear_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 32                     # embedding dimension
WIDTHS = [2, 3, 4, 5]      # convolution kernel widths
F = 64                     # filters per width
TOTAL_FILTERS = F * len(WIDTHS)
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (already subtracted max)."""
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x D
    emb = (rng.normal(0, 1/math.sqrt(D), (256, D))).astype(np.float32)
    # Conv filters: for each width, F x D x w
    conv_w = []
    conv_b = []
    for w in WIDTHS:
        scale = math.sqrt(2.0 / (D * w))
        conv_w.append((rng.normal(0, scale, (F, D, w))).astype(np.float32))
        conv_b.append(np.zeros(F, np.float32))
    # Linear: total_filters x C
    lin_w = (rng.normal(0, math.sqrt(2.0 / TOTAL_FILTERS), (TOTAL_FILTERS, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb] + [p for pair in zip(conv_w, conv_b) for p in pair] + [lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute embedding lookup indices for speed
    # X_bytes is (n, 16), we'll use it to index emb

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, 16)
            yy = y[idx]                # (B,)
            B = len(idx)

            # Forward
            # Embedding lookup: (B, 16, D)
            x_emb = emb[xb]            # (B, 16, D)
            # Convolutions + ReLU + max-over-time pooling
            pool_out = []              # list of (B, F)
            conv_grads = []            # store for backward: (x_emb, conv_out_pre_relu, max_pos)
            for wi, w in enumerate(WIDTHS):
                W = conv_w[wi]         # (F, D, w)
                b = conv_b[wi]         # (F,)
                # Convolution: for each position p in 0..16-w
                # We'll compute via im2col for simplicity (small sizes)
                # x_emb: (B, 16, D) -> im2col: (B, 16-w+1, D*w)
                # Actually we can do direct loops for clarity and because B is small (64)
                # But we'll vectorize over batch and filters.
                # Reshape x_emb to (B, 16, D, 1) and W to (1, F, D, w) and use sliding window?
                # Simpler: use numpy's stride_tricks for sliding window.
                from numpy.lib.stride_tricks import sliding_window_view
                windows = sliding_window_view(x_emb, (w, D), axis=(1,2))  # (B, 16-w+1, 1, D, w) -> squeeze
                windows = windows.squeeze(2)  # (B, 16-w+1, D, w)
                # Now windows[b, p, :, :] is (D, w)
                # Compute conv: sum_{d,k} windows[b,p,d,k] * W[f,d,k] + b[f]
                # Einstein: bpdk, fdk -> bpf
                conv_out = np.einsum('bpdk,fdk->bpf', windows, W) + b  # (B, 16-w+1, F)
                relu_out = np.maximum(conv_out, 0)
                # Max over time (axis=1)
                max_vals = relu_out.max(axis=1)          # (B, F)
                max_pos = relu_out.argmax(axis=1)        # (B, F)
                pool_out.append(max_vals)
                conv_grads.append((windows, relu_out, max_pos, W, b))

            # Concatenate pooled features: (B, total_filters)
            h = np.concatenate(pool_out, axis=1)
            # Linear
            logits = h @ lin_w + lin_b                    # (B, C)
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yy)  # (B, C)

            # Backward
            # Linear
            g_lin_w = h.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_h = g_logits @ lin_w.T                      # (B, total_filters)

            # Split g_h per width
            grad_idx = 0
            param_idx = 1  # params[0] is emb, then conv_w[0], conv_b[0], conv_w[1], ...
            for wi, w in enumerate(WIDTHS):
                g_h_w = g_h[:, grad_idx:grad_idx+F]       # (B, F)
                grad_idx += F
                windows, relu_out, max_pos, W, b = conv_grads[wi]
                # Backward through max pooling: only max position gets gradient
                # relu_out shape (B, P, F) where P = 16-w+1
                g_relu = np.zeros_like(relu_out)
                # Use advanced indexing
                b_idx = np.arange(B)[:, None]              # (B,1)
                f_idx = np.arange(F)[None, :]              # (1,F)
                g_relu[b_idx, max_pos, f_idx] = g_h_w
                # Backward through ReLU
                g_conv = g_relu * (relu_out > 0)
                # Backward through convolution
                # g_conv: (B, P, F)
                # windows: (B, P, D, w)
                # W: (F, D, w)
                # g_W[f,d,k] = sum_{b,p} g_conv[b,p,f] * windows[b,p,d,k]
                g_W = np.einsum('bpf,bpdk->fdk', g_conv, windows) + L2 * W
                g_b = g_conv.sum(axis=(0,1))
                # Gradient w.r.t. windows (for embedding gradient)
                # g_windows[b,p,d,k] = sum_f g_conv[b,p,f] * W[f,d,k]
                g_windows = np.einsum('bpf,fdk->bpdk', g_conv, W)
                # Now accumulate gradient to embedding
                # windows are views of x_emb, so we need to add g_windows to the corresponding positions in x_emb gradient.
                # x_emb shape (B, 16, D). We'll create g_x_emb (B, 16, D) and use sliding_window_view again to add.
                g_x_emb_w = np.zeros_like(x_emb)
                # Use sliding_window_view on g_x_emb_w to add g_windows
                g_windows_view = sliding_window_view(g_x_emb_w, (w, D), axis=(1,2)).squeeze(2)
                np.add.at(g_windows_view, (slice(None), slice(None), slice(None), slice(None)), g_windows)
                # But np.add.at with slices doesn't work directly; we need to iterate or use a different approach.
                # Since dimensions are small, we can just loop over positions.
                # Actually we can use the fact that each position in x_emb contributes to w windows.
                # We'll do a simple loop over p for clarity.
                g_x_emb_w = np.zeros_like(x_emb)
                for p in range(16 - w + 1):
                    g_x_emb_w[:, p:p+w, :] += g_windows[:, p, :, :].transpose(0,2,1)  # g_windows[:,p] is (B, D, w) -> need (B, w, D)
                # But careful: g_windows[:, p, :, :] is (B, D, w). To add to g_x_emb_w[:, p:p+w, :] which is (B, w, D), we transpose.
                # So g_x_emb_w[:, p:p+w, :] += g_windows[:, p, :, :].transpose(0,2,1)

                # However, we also have to consider that multiple widths will contribute to g_x_emb.
                # We'll accumulate g_x_emb across widths.
                if wi == 0:
                    g_x_emb = g_x_emb_w
                else:
                    g_x_emb += g_x_emb_w

                # Update conv params
                for p, g in zip([conv_w[wi], conv_b[wi]], [g_W, g_b]):
                    p -= LR * (m[param_idx] * 0.9 + 0.1 * g) / (1 - 0.9**(t+1)) / (np.sqrt(v[param_idx] * 0.999 + 0.001 * g*g) / (1 - 0.999**(t+1)) + 1e-8)
                    param_idx += 1

            # Update linear params
            for p, g in zip([lin_w, lin_b], [g_lin_w, g_lin_b]):
                p -= LR * (m[param_idx] * 0.9 + 0.1 * g) / (1 - 0.9**(t+1)) / (np.sqrt(v[param_idx] * 0.999 + 0.001 * g*g) / (1 - 0.999**(t+1)) + 1e-8)
                param_idx += 1

            # Update embedding
            # g_x_emb is (B, 16, D). We need to accumulate per byte value.
            # For each example b, position j, byte value xb[b,j], add g_x_emb[b,j,:] to emb_grad[xb[b,j]]
            emb_grad = np.zeros_like(emb)
            for b in range(B):
                for j in range(16):
                    emb_grad[xb[b, j]] += g_x_emb[b, j]
            emb_grad += L2 * emb
            # Update emb
            emb -= LR * (m[0] * 0.9 + 0.1 * emb_grad) / (1 - 0.9**(t+1)) / (np.sqrt(v[0] * 0.999 + 0.001 * emb_grad*emb_grad) / (1 - 0.999**(t+1)) + 1e-8)

            t += 1

    # After training, write weights
    # Format: magic, D, num_widths, widths[4], F, C
    # Then float32: emb[256*D], then for each width: conv_w[F*D*w], conv_b[F]
    # Then lin_w[total_filters*C], lin_b[C]
    header = struct.pack("<IIIIIII", 0x434E4E31, D, len(WIDTHS), *WIDTHS, F, C)
    # Pad widths to 4 if needed (already 4)
    out = header
    out += emb.astype("<f4").tobytes()
    for wi, w in enumerate(WIDTHS):
        out += conv_w[wi].astype("<f4").tobytes()
        out += conv_b[wi].astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-char-cnn inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index).
 * Weights format: magic 0x434E4E31, uint32 D, num_widths, widths[4], F, C;
 * float32 emb[256*D], then per width: conv_w[F*D*w], conv_b[F];
 * then lin_w[total_filters*C], lin_b[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 32) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t D = hdr[1];
    uint32_t num_widths = hdr[2];
    uint32_t widths[4];
    for (int i = 0; i < 4; i++) widths[i] = hdr[3 + i];
    uint32_t F = hdr[7];
    uint32_t C = hdr[8];
    if (C < 1 || C > 256 || D == 0 || F == 0 || num_widths > 4) { fprintf(stderr, "bad header\n"); return 3; }

    // Pointers into weight buffer after header (32 bytes)
    const float *p = (const float *)(wb + 32);
    const float *emb = p; p += 256 * D;
    const float *conv_w[4] = {0};
    const float *conv_b[4] = {0};
    for (int wi = 0; wi < num_widths; wi++) {
        uint32_t w = widths[wi];
        conv_w[wi] = p; p += F * D * w;
        conv_b[wi] = p; p += F;
    }
    const float *lin_w = p; p += (F * num_widths) * C;
    const float *lin_b = p; p += C;

    // Validate total size
    if ((const unsigned char *)p - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_emb = malloc(16 * D * sizeof(float));
    float *pool_out = malloc(F * num_widths * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *conv_out = malloc(16 * F * sizeof(float)); // max positions 16, but we'll use max over 16-w+1

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Embedding lookup
        for (int j = 0; j < 16; j++) {
            const float *e = emb + xi[j] * D;
            memcpy(x_emb + j * D, e, D * sizeof(float));
        }

        // Convolution + ReLU + max-over-time pooling
        int pool_idx = 0;
        for (int wi = 0; wi < num_widths; wi++) {
            uint32_t w = widths[wi];
            const float *W = conv_w[wi];
            const float *b = conv_b[wi];
            int P = 16 - w + 1;
            // For each filter
            for (int f = 0; f < F; f++) {
                float max_val = -INFINITY;
                // For each position
                for (int p = 0; p < P; p++) {
                    float sum = b[f];
                    // Dot product: sum_{d,k} x_emb[(p+k)*D + d] * W[f*D*w + d*w + k]
                    for (int d = 0; d < D; d++) {
                        for (int kk = 0; kk < w; kk++) {
                            sum += x_emb[(p + kk) * D + d] * W[f * D * w + d * w + kk];
                        }
                    }
                    // ReLU
                    if (sum < 0) sum = 0;
                    if (sum > max_val) max_val = sum;
                }
                pool_out[pool_idx++] = max_val;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F * num_widths; f++) {
                sum += pool_out[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb);
    free(pool_out);
    free(logits);
    free(conv_out);
    return 0;
}
```