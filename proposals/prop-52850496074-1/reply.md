```hypothesis
Family: label-cnn1d (1D convolutional net on byte embeddings).  
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small 1D CNN with embedding captures these better than independent per-byte linear models.  
Failure sign: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN on byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Embedding(256,8) -> Conv1D(16 filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(16,2).
Adam lr=1e-3, batch=64, epochs=50, class-weighted cross-entropy."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
EMBED_DIM = 8
NUM_FILTERS = 16
KERNEL_SIZE = 3
BATCH = 64
EPOCHS = 50
LR = 1e-3
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, L = X_bytes.shape
    assert L == 64
    C = card["classes"]
    assert C == 2

    # Class weights for imbalance
    pos_rate = y.mean()
    w0 = 1.0 / (1 - pos_rate) if pos_rate < 1 else 1.0
    w1 = 1.0 / pos_rate if pos_rate > 0 else 1.0
    class_weight = np.array([w0, w1], dtype=np.float32)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: [256, EMBED_DIM]
    scale = math.sqrt(6.0 / (256 + EMBED_DIM))
    Embed = (rng.uniform(-scale, scale, (256, EMBED_DIM))).astype(np.float32)
    # Conv: [NUM_FILTERS, EMBED_DIM, KERNEL_SIZE]
    scale = math.sqrt(6.0 / (EMBED_DIM * KERNEL_SIZE + NUM_FILTERS))
    W_conv = (rng.uniform(-scale, scale, (NUM_FILTERS, EMBED_DIM, KERNEL_SIZE))).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # FC: [NUM_FILTERS, C]
    scale = math.sqrt(6.0 / (NUM_FILTERS + C))
    W_fc = (rng.uniform(-scale, scale, (NUM_FILTERS, C))).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [Embed, W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute padding indices for convolution (pad=1 on both sides)
    pad = KERNEL_SIZE // 2
    # We'll implement convolution manually for speed and clarity

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_bytes[idx]          # [B, 64] uint8
            y_batch = y[idx]                # [B]
            B = len(idx)

            # Forward
            # Embedding lookup: [B, 64, EMBED_DIM]
            emb = Embed[x_batch]            # fancy indexing works

            # Conv1D with padding=1: output length = 64
            # We'll pad emb with zeros on time dimension
            emb_pad = np.pad(emb, ((0,0), (pad,pad), (0,0)), mode='constant')  # [B, 66, EMBED_DIM]
            conv_out = np.zeros((B, L, NUM_FILTERS), dtype=np.float32)
            for f in range(NUM_FILTERS):
                # vectorized over batch and time
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += np.dot(emb_pad[:, k:k+L, :], W_conv[f, :, k])
                conv_out[:, :, f] += b_conv[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling over time
            pool_out = relu_out.max(axis=1)   # [B, NUM_FILTERS]

            # Linear
            logits = pool_out @ W_fc + b_fc   # [B, C]

            # Softmax + cross-entropy with class weights
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            # Apply class weights
            dlogits *= class_weight[y_batch][:, None]
            dlogits /= B

            # Backward
            # FC
            dW_fc = pool_out.T @ dlogits
            db_fc = dlogits.sum(axis=0)
            dpool = dlogits @ W_fc.T

            # Max pooling backward: only max positions get gradient
            # We need argmax indices from forward
            max_indices = relu_out.argmax(axis=1)  # [B, NUM_FILTERS]
            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    drelu[b, max_indices[b, f], f] = dpool[b, f]

            # ReLU backward
            dconv = drelu * (conv_out > 0)

            # Conv backward
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            demb_pad = np.zeros_like(emb_pad)
            for f in range(NUM_FILTERS):
                db_conv[f] = dconv[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    # dW_conv[f, :, k] = emb_pad[:, k:k+L, :].transpose(0,2,1) @ dconv[:, :, f]  -> [EMBED_DIM]
                    # Actually: for each batch, emb_pad[b, k:k+L, :] is [L, EMBED_DIM], dconv[b, :, f] is [L]
                    # Sum over batch and time: sum_b sum_t emb_pad[b, t+k, :] * dconv[b, t, f]
                    dW_conv[f, :, k] = np.sum(emb_pad[:, k:k+L, :] * dconv[:, :, f][:, :, None], axis=(0,1))
                    # Gradient w.r.t emb_pad
                    demb_pad[:, k:k+L, :] += dconv[:, :, f][:, :, None] * W_conv[f, :, k]

            # Remove padding from demb_pad
            demb = demb_pad[:, pad:pad+L, :]

            # Embedding backward: scatter add
            dEmbed = np.zeros_like(Embed)
            np.add.at(dEmbed, x_batch, demb)

            grads = [dEmbed, dW_conv, db_conv, dW_fc, db_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights
    # Magic: 0x434E4E31 ("CNN1" little-endian)
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, EMBED_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    # Flatten all params in order
    out_bytes = header
    out_bytes += Embed.astype("<f4").tobytes()
    out_bytes += W_conv.astype("<f4").tobytes()
    out_bytes += b_conv.astype("<f4").tobytes()
    out_bytes += W_fc.astype("<f4").tobytes()
    out_bytes += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int EMBED_DIM = hd[1];
    int NUM_FILTERS = hd[2];
    int KERNEL_SIZE = hd[3];
    int C = hd[4];
    if (C != 2 || EMBED_DIM != 8 || NUM_FILTERS != 16 || KERNEL_SIZE != 3) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    const int L = 64;
    const int PAD = KERNEL_SIZE / 2;
    const int L_PAD = L + 2 * PAD;

    // Pointers into weight buffer
    const float *p = (const float *)(hd + 5);
    const float *Embed = p; p += 256 * EMBED_DIM;
    const float *W_conv = p; p += NUM_FILTERS * EMBED_DIM * KERNEL_SIZE;
    const float *b_conv = p; p += NUM_FILTERS;
    const float *W_fc = p; p += NUM_FILTERS * C;
    const float *b_fc = p; p += C;
    // Validate size
    if ((const unsigned char *)p != wbuf + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate buffers (reuse per record)
    float emb[L][EMBED_DIM];
    float emb_pad[L_PAD][EMBED_DIM];
    float conv_out[L][NUM_FILTERS];
    float pool_out[NUM_FILTERS];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Embedding lookup
        for (int t = 0; t < L; t++) {
            const float *e = Embed + xi[t] * EMBED_DIM;
            for (int d = 0; d < EMBED_DIM; d++) emb[t][d] = e[d];
        }

        // Pad with zeros
        memset(emb_pad, 0, sizeof(emb_pad));
        for (int t = 0; t < L; t++)
            memcpy(emb_pad[t + PAD], emb[t], EMBED_DIM * sizeof(float));

        // Conv1D + ReLU
        for (int f = 0; f < NUM_FILTERS; f++) {
            const float *wf = W_conv + f * EMBED_DIM * KERNEL_SIZE;
            float bias = b_conv[f];
            for (int t = 0; t < L; t++) {
                float sum = bias;
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    const float *win = emb_pad[t + kk];
                    for (int d = 0; d < EMBED_DIM; d++) sum += win[d] * wf[kk * EMBED_DIM + d];
                }
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < NUM_FILTERS; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < L; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < NUM_FILTERS; f++) sum += pool_out[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```