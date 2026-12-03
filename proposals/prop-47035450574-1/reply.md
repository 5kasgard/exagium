```hypothesis
We propose a character-level CNN (label-cnn) with weight-shared convolutions over the 16-byte context. It uses embeddings, multiple filter widths (3,4,5) with max-over-time pooling, and a dense output layer. This architecture captures local n-gram features of varying lengths with far fewer parameters than position-wise models, enabling better generalization on the small (24k) training set. If dev accuracy does not exceed 0.5157 (label-kn), the inductive bias is insufficient for this data scale.
```

```python
"""Character-level CNN for next-byte prediction (label-cnn).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: embedding (32) -> conv1d (widths 3,4,5, 64 filters each, ReLU) -> max-over-time pool -> dense (65).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=30.
Weights format (little-endian):
  int32 magic=0x434E4E31 ('CNN1'), emb_dim, n_filters, widths[3], n_classes
  float32 emb[256*emb_dim]
  float32 conv_w[sum(widths)*n_filters*emb_dim]
  float32 conv_b[3*n_filters]
  float32 dense_w[(3*n_filters)*n_classes]
  float32 dense_b[n_classes]
"""
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
N_FILTERS = 64
WIDTHS = (3, 4, 5)
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 30
SEED = 1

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
    n, d = X.shape
    C = card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    # He initialization for embeddings and conv
    scale_emb = math.sqrt(2.0 / EMB_DIM)
    emb = (rng.normal(0, scale_emb, (256, EMB_DIM))).astype(np.float32)

    conv_w = []
    conv_b = []
    for w in WIDTHS:
        fan_in = w * EMB_DIM
        scale = math.sqrt(2.0 / fan_in)
        conv_w.append((rng.normal(0, scale, (N_FILTERS, w, EMB_DIM))).astype(np.float32))
        conv_b.append(np.zeros(N_FILTERS, dtype=np.float32))
    conv_w = np.concatenate([cw.reshape(N_FILTERS, -1) for cw in conv_w], axis=1)  # (N_FILTERS, sum(w)*EMB_DIM)
    conv_b = np.concatenate(conv_b)

    dense_in = 3 * N_FILTERS
    scale_dense = math.sqrt(2.0 / dense_in)
    dense_w = (rng.normal(0, scale_dense, (dense_in, C))).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, 16) uint8
        B = Xb.shape[0]
        # Embedding lookup
        X_emb = emb[Xb]  # (B, 16, EMB_DIM)
        pool_out = []
        for idx, w in enumerate(WIDTHS):
            # Convolution: (B, 16-w+1, N_FILTERS)
            # We'll do im2col: (B, 16-w+1, w*EMB_DIM) @ conv_w_slice.T -> (B, 16-w+1, N_FILTERS)
            # Since 16 is small, we can loop over positions.
            # Precompute slice of conv_w for this width
            start = sum(WIDTHS[:idx]) * EMB_DIM
            end = start + w * EMB_DIM
            W_slice = conv_w[:, start:end]  # (N_FILTERS, w*EMB_DIM)
            b_slice = conv_b[idx * N_FILTERS:(idx + 1) * N_FILTERS]
            out_pos = 16 - w + 1
            conv_out = np.empty((B, out_pos, N_FILTERS), dtype=np.float32)
            for p in range(out_pos):
                window = X_emb[:, p:p + w, :].reshape(B, -1)  # (B, w*EMB_DIM)
                conv_out[:, p, :] = window @ W_slice.T + b_slice
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # Max over time
            pool_out.append(conv_out.max(axis=1))  # (B, N_FILTERS)
        feat = np.concatenate(pool_out, axis=1)  # (B, 3*N_FILTERS)
        logits = feat @ dense_w + dense_b
        return logits, feat, X_emb

    def softmax_cross_entropy_grad(logits, yb):
        # logits: (B, C)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, feat, X_emb = forward(Xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Dense grad
            grad_dense_w = feat.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)

            # Backprop to pool_out
            grad_feat = grad_logits @ dense_w.T  # (B, 3*N_FILTERS)

            # Backprop through max-over-time and ReLU and conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_X_emb = np.zeros_like(X_emb)

            for idx_w, w in enumerate(WIDTHS):
                start = sum(WIDTHS[:idx_w]) * EMB_DIM
                end = start + w * EMB_DIM
                W_slice = conv_w[:, start:end]  # (N_FILTERS, w*EMB_DIM)
                grad_feat_w = grad_feat[:, idx_w * N_FILTERS:(idx_w + 1) * N_FILTERS]  # (B, N_FILTERS)

                # Max-over-time: we need to know which position had the max.
                # Recompute conv_out for this width to get argmax.
                out_pos = 16 - w + 1
                conv_out = np.empty((len(Xb), out_pos, N_FILTERS), dtype=np.float32)
                for p in range(out_pos):
                    window = X_emb[:, p:p + w, :].reshape(len(Xb), -1)
                    conv_out[:, p, :] = window @ W_slice.T + conv_b[idx_w * N_FILTERS:(idx_w + 1) * N_FILTERS]
                np.maximum(conv_out, 0, out=conv_out)
                argmax_pos = conv_out.argmax(axis=1)  # (B, N_FILTERS)

                # Gradient wrt conv_out (before maxpool)
                grad_conv_out = np.zeros_like(conv_out)
                for b in range(len(Xb)):
                    for f in range(N_FILTERS):
                        grad_conv_out[b, argmax_pos[b, f], f] = grad_feat_w[b, f]

                # ReLU gradient
                grad_conv_out[conv_out <= 0] = 0.0

                # Convolution gradient
                for p in range(out_pos):
                    window = X_emb[:, p:p + w, :].reshape(len(Xb), -1)  # (B, w*EMB_DIM)
                    grad_conv_w[:, start + p * EMB_DIM * w : start + (p + 1) * EMB_DIM * w] += grad_conv_out[:, p, :].T @ window
                    grad_X_emb[:, p:p + w, :] += (grad_conv_out[:, p, :] @ W_slice).reshape(len(Xb), w, EMB_DIM)

                grad_conv_b[idx_w * N_FILTERS:(idx_w + 1) * N_FILTERS] = grad_conv_out.sum(axis=(0, 1))

            grad_conv_w += L2 * conv_w
            # Embedding gradient
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, Xb.ravel(), grad_X_emb.ravel())

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, EMB_DIM, N_FILTERS, *WIDTHS, C)
    # Flatten conv_w in order of widths
    conv_w_packed = []
    for idx_w, w in enumerate(WIDTHS):
        start = sum(WIDTHS[:idx_w]) * EMB_DIM
        end = start + w * EMB_DIM
        conv_w_packed.append(conv_w[:, start:end].ravel())
    conv_w_packed = np.concatenate(conv_w_packed)
    out = header
    out += emb.astype("<f4").tobytes()
    out += conv_w_packed.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Character-level CNN inference (label-cnn).
 * ./infer weights.bin in.rec N
 * Weights format: see train.py. Input records: 16 bytes each. Output: 1 byte class index. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int emb_dim = hdr[1], n_filters = hdr[2];
    int widths[3] = {hdr[3], hdr[4], hdr[5]};
    int C = hdr[6];
    if (C != 65 || emb_dim != 32 || n_filters != 64 ||
        widths[0] != 3 || widths[1] != 4 || widths[2] != 5) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }

    const float *p = (const float *)(hdr + 7);
    const float *emb = p; p += 256 * emb_dim;
    const float *conv_w = p; p += (3 + 4 + 5) * n_filters * emb_dim;
    const float *conv_b = p; p += 3 * n_filters;
    const float *dense_w = p; p += 3 * n_filters * C;
    const float *dense_b = p; p += C;
    if ((const uint8_t *)p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *X_emb = malloc(16 * emb_dim * sizeof(float));
    float *conv_out = malloc(16 * n_filters * sizeof(float)); // max possible positions 16
    float *feat = malloc(3 * n_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Embedding lookup
        for (int t = 0; t < 16; t++) {
            const float *e = emb + xi[t] * emb_dim;
            memcpy(X_emb + t * emb_dim, e, emb_dim * sizeof(float));
        }

        // Convolutions and max-over-time pooling
        int feat_idx = 0;
        for (int w_idx = 0; w_idx < 3; w_idx++) {
            int w = widths[w_idx];
            int out_pos = 16 - w + 1;
            const float *W_slice = conv_w + (w_idx == 0 ? 0 : (w_idx == 1 ? 3 * n_filters * emb_dim : (3+4) * n_filters * emb_dim));
            const float *b_slice = conv_b + w_idx * n_filters;

            for (int f = 0; f < n_filters; f++) {
                float max_val = -1e30f;
                for (int p = 0; p < out_pos; p++) {
                    float sum = b_slice[f];
                    for (int u = 0; u < w; u++) {
                        const float *x_emb = X_emb + (p + u) * emb_dim;
                        const float *w_f = W_slice + f * w * emb_dim + u * emb_dim;
                        for (int d = 0; d < emb_dim; d++) {
                            sum += x_emb[d] * w_f[d];
                        }
                    }
                    if (sum > max_val) max_val = sum;
                }
                feat[feat_idx++] = max_val > 0 ? max_val : 0; // ReLU
            }
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < 3 * n_filters; f++) {
                sum += feat[f] * dense_w[f * C + c];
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