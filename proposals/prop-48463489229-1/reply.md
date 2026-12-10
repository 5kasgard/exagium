```hypothesis
We propose "label-cnn": a 1-layer character CNN with embeddings, a single 1D convolution (kernel 3, padding 1), ReLU, global average pooling, and a linear classifier. Weight sharing across the 16 positions captures local n-gram patterns more efficiently than position-wise MLPs, while the embedding layer learns distributed representations. This should beat interpolated Kneser-Ney (dev 0.5157) by modeling non-linear combinations of n-grams. If dev accuracy ≤ 0.52, the hypothesis fails.
```

```python
"""label-cnn: 1D CNN for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: embedding(256,E) -> Conv1d(E,H,k=3,pad=1) -> ReLU -> GlobalAvgPool -> Linear(H,C) -> softmax.
Exported weights: magic, d,E,H,C,K; embedding[256,E], conv_w[H,E,K], conv_b[H], fc_w[C,H], fc_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori)
E = 64          # embedding dimension
H = 128         # convolution output channels
K = 3           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, w, b):
    # x: (N, L, Cin), w: (Cout, Cin, K), b: (Cout,)
    N, L, Cin = x.shape
    Cout, _, K = w.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    # im2col
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (K, Cin), axis=(1,2))  # (N, L, K, Cin)
    cols = cols.reshape(N, L, -1)  # (N, L, Cin*K)
    w_flat = w.reshape(Cout, -1)   # (Cout, Cin*K)
    out = cols @ w_flat.T + b      # (N, L, Cout)
    return out

def conv1d_backward(x, w, b, grad_out):
    # x: (N, L, Cin), w: (Cout, Cin, K), grad_out: (N, L, Cout)
    N, L, Cin = x.shape
    Cout, _, K = w.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (K, Cin), axis=(1,2)).reshape(N, L, -1)
    # grad_w: (Cout, Cin*K)
    grad_w = grad_out.reshape(-1, Cout).T @ cols.reshape(-1, Cin*K)  # (Cout, Cin*K)
    grad_w = grad_w.reshape(Cout, Cin, K)
    grad_b = grad_out.sum(axis=(0,1))
    # grad_x: (N, L, Cin)
    w_flat = w.reshape(Cout, -1)
    grad_cols = grad_out @ w_flat  # (N, L, Cin*K)
    grad_cols = grad_cols.reshape(N, L, K, Cin)
    grad_x_pad = np.zeros_like(x_pad)
    for i in range(K):
        grad_x_pad[:, i:i+L, :] += grad_cols[:, :, i, :]
    grad_x = grad_x_pad[:, pad:pad+L, :]
    return grad_x, grad_w, grad_b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, d = X_bytes.shape
    assert d == 16

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    scale_emb = math.sqrt(3.0 / E)
    emb = rng.uniform(-scale_emb, scale_emb, (256, E)).astype(np.float32)
    scale_conv = math.sqrt(6.0 / (E * K))
    conv_w = rng.uniform(-scale_conv, scale_conv, (H, E, K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    scale_fc = math.sqrt(6.0 / H)
    fc_w = rng.uniform(-scale_fc, scale_fc, (C, H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # embedding lookup
        x_emb = emb[X_batch]  # (B, d, E)
        # conv1
        h = conv1d_forward(x_emb, conv_w, conv_b)  # (B, d, H)
        h = np.maximum(h, 0)  # ReLU
        # global average pool
        pooled = h.mean(axis=1)  # (B, H)
        # fc
        logits = pooled @ fc_w.T + fc_b  # (B, C)
        return x_emb, h, pooled, logits

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        grad_logits = probs
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        return loss, grad_logits.astype(np.float32)

    def backward(x_emb, h, pooled, grad_logits):
        # grad_fc
        grad_fc_w = grad_logits.T @ pooled  # (C, H)
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w  # (B, H)
        # grad_pool (broadcast over d)
        grad_h = grad_pooled[:, None, :] / d  # (B, d, H)
        # grad_relu
        grad_h[h <= 0] = 0
        # grad_conv
        grad_x_emb, grad_conv_w, grad_conv_b = conv1d_backward(x_emb, conv_w, conv_b, grad_h)
        # grad_emb: accumulate over positions
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, X_batch.ravel(), grad_x_emb.reshape(-1, E))
        return grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            x_emb, h, pooled, logits = forward(X_batch)
            loss, grad_logits = loss_and_grad(logits, y_batch)
            epoch_loss += loss * len(idx)
            batches += 1
            grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b = backward(x_emb, h, pooled, grad_logits)
            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                # L2 regularization on weights (not biases)
                if i in (0, 1, 3):  # emb, conv_w, fc_w
                    gr = gr + L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        epoch_loss /= N
        print(f"epoch {epoch+1}/{EPOCHS} loss={epoch_loss:.4f}", file=sys.stderr)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, E, H, C, K)
    # Order: emb, conv_w, conv_b, fc_w, fc_b
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4], K = hd[5];
    if (d != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + H * E * K + H + C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(hd + 6);
    float *emb = p; p += 256 * E;
    float *conv_w = p; p += H * E * K;
    float *conv_b = p; p += H;
    float *fc_w = p; p += C * H;
    float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * H * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }

        // Conv1D with padding=1 (K=3)
        for (int t = 0; t < d; t++) {
            for (int h = 0; h < H; h++) {
                float sum = conv_b[h];
                for (int kt = 0; kt < K; kt++) {
                    int src = t + kt - 1;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + (h * E * K + kt * E);
                        const float *xe = x_emb + src * E;
                        for (int e = 0; e < E; e++) sum += xe[e] * w[e];
                    }
                }
                conv_out[t * H + h] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * H + h];
            pooled[h] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * fc_w[c * H + h];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```