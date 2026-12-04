```hypothesis
A 1D convolutional network with an embedding layer, one convolutional layer (ReLU), global max pooling, and a linear classifier. It captures local character n-gram patterns with learned distributed representations, which should generalize better than Kneser-Ney smoothing on the 16-byte context. If dev accuracy does not exceed 0.5157, the architecture is insufficient for this task.
```

```python
"""1D CNN family for character-level language modeling.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embedding (256x16) -> conv1d (32 filters, kernel 3, padding 1, ReLU)
-> global max pool -> linear (65). Adam lr=3e-3, L2=1e-4, batch=64, early stopping on last 20%."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
E = 16          # embedding dimension
F = 32          # number of filters
K = 3           # kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def cross_entropy(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    dlogits = probs.copy()
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    return loss, dlogits

def im2col(x_padded, K):
    # x_padded: (B, 16+2, E) -> windows (B, 16, K, E)
    B, Lp, E = x_padded.shape
    assert Lp == 16 + 2
    strides = x_padded.strides
    return np.lib.stride_tricks.sliding_window_view(x_padded, (K, E), axis=(1,2))[:, :, 0, :]  # (B, 16, K, E)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    shapes = [p.shape for p in params]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch, training=True):
        B = X_batch.shape[0]
        # Embedding lookup
        x_emb = emb[X_batch]  # (B, 16, E)
        # Pad for convolution (left and right with zeros)
        x_pad = np.pad(x_emb, ((0,0), (1,1), (0,0)), mode='constant')  # (B, 18, E)
        # im2col -> (B, 16, K, E)
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, (K, E), axis=(1,2))[:, :, 0, :]
        # Convolution: (B, 16, F)
        conv_out = np.einsum('bpke,fke->bpf', windows, conv_w) + conv_b
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over positions
        pool_out = relu_out.max(axis=1)  # (B, F)
        # Linear
        logits = pool_out @ fc_w.T + fc_b  # (B, C)
        cache = (X_batch, x_emb, windows, conv_out, relu_out, pool_out) if training else None
        return logits, cache

    def backward(cache, dlogits):
        X_batch, x_emb, windows, conv_out, relu_out, pool_out = cache
        B = X_batch.shape[0]
        # Linear backward
        dfc_w = dlogits.T @ pool_out  # (C, F)
        dfc_b = dlogits.sum(axis=0)   # (C,)
        dpool = dlogits @ fc_w        # (B, F)
        # Max pool backward: only the max position gets gradient
        # Find argmax indices
        max_idx = relu_out.argmax(axis=1)  # (B, F)
        drelu = np.zeros_like(relu_out)
        drelu[np.arange(B)[:, None], max_idx, np.arange(F)] = dpool
        # ReLU backward
        dconv = drelu * (conv_out > 0)
        # Convolution backward
        dconv_b = dconv.sum(axis=(0,1))  # (F,)
        # dw: sum over batch and positions of dconv * windows
        # dconv: (B, 16, F), windows: (B, 16, K, E) -> dw: (F, E, K)
        dconv_w = np.einsum('bpf,bpke->fke', dconv, windows)
        # dx_col: dconv @ conv_w -> (B, 16, K, E)
        dx_col = np.einsum('bpf,fke->bpke', dconv, conv_w)
        # Col2im: accumulate gradients on padded embeddings
        dx_pad = np.zeros((B, 18, E), np.float32)
        # sliding_window_view is a view, so we can add directly? Better to use np.add.at
        # We'll loop over positions (16) for simplicity (small)
        for p in range(16):
            dx_pad[:, p:p+K, :] += dx_col[:, p, :, :]
        # Remove padding
        dx_emb = dx_pad[:, 1:-1, :]  # (B, 16, E)
        # Embedding backward: scatter-add
        demb = np.zeros_like(emb)
        np.add.at(demb, X_batch, dx_emb)
        return [demb, dconv_w, dconv_b, dfc_w, dfc_b]

    def evaluate(X_data, y_data):
        correct = 0
        for s in range(0, len(X_data), BATCH):
            xb = X_data[s:s+BATCH]
            yb = y_data[s:s+BATCH]
            logits, _ = forward(xb, training=False)
            pred = logits.argmax(axis=1)
            correct += (pred == yb).sum()
        return correct / len(X_data)

    best_val_acc = -1.0
    best_epoch = 0
    wait = 0

    # Training loop on train split
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, cache = forward(xb)
            loss, dlogits = cross_entropy(logits, yb)
            grads = backward(cache, dlogits)
            # L2 regularization
            for i, (p, g) in enumerate(zip(params, grads)):
                if i in (1, 3):  # conv_w, fc_w
                    g += L2 * p
            # Adam update
            t += 1
            for i, (p, g, m, v) in enumerate(zip(params, grads, adam_m, adam_v)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Retrain on full data for best_epoch epochs
    # Reinitialize
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, fc_w, fc_b]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb)
            loss, dlogits = cross_entropy(logits, yb)
            grads = backward(cache, dlogits)
            for i, (p, g) in enumerate(zip(params, grads)):
                if i in (1, 3):
                    g += L2 * p
            t += 1
            for i, (p, g, m, v) in enumerate(zip(params, grads, adam_m, adam_v)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic(4), d, E, F, K, C (5 int32), then float32 arrays in order:
    # emb (256*E), conv_w (F*E*K), conv_b (F), fc_w (C*F), fc_b (C)
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    blob = header
    blob += emb.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for character-level language modeling.
 * ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || E != 16 || F != 32 || K != 3 || C != 65) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    long expected_floats = 256L*E + F*E*K + F + C*F + C;
    if (nw != 24 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L*E;
    const float *conv_b = conv_w + F*E*K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C*F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_emb[16][16];          // embedded input
    float x_pad[18][16];          // padded embeddings
    float conv_out[16][32];       // convolution output
    float pool_out[32];           // max pooled
    float logits[65];             // final logits

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < 16; p++) {
            const float *e = emb + xi[p] * E;
            for (int j = 0; j < E; j++) x_emb[p][j] = e[j];
        }
        // Pad with zeros
        for (int j = 0; j < E; j++) x_pad[0][j] = 0.0f;
        for (int p = 0; p < 16; p++) for (int j = 0; j < E; j++) x_pad[p+1][j] = x_emb[p][j];
        for (int j = 0; j < E; j++) x_pad[17][j] = 0.0f;

        // Convolution
        for (int f = 0; f < F; f++) {
            const float *bias = &conv_b[f];
            for (int p = 0; p < 16; p++) {
                float sum = *bias;
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((f * E + 0) * K + kk); // w[f][*][kk]
                    const float *xw = x_pad[p + kk];
                    for (int j = 0; j < E; j++) sum += xw[j] * w[j * K];
                }
                conv_out[p][f] = sum;
            }
        }
        // ReLU and global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int p = 0; p < 16; p++) {
                float v = conv_out[p][f];
                if (v > 0) { if (v > maxv) maxv = v; }
                else { if (0 > maxv) maxv = 0; }
            }
            pool_out[f] = maxv;
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[c * F + f];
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