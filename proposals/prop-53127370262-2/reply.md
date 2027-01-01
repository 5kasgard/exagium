```hypothesis
Family: label-cnn1d (1D convolution + global max pooling)
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can detect better than per-position linear models. Kernel size 3 captures local derivatives; max pooling provides translation invariance.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with per-position z-scored embedding, kernel 3, 16 channels, global max pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports compact weight file for infer.c."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
H = 16          # number of convolutional channels
K = 3           # kernel size (odd, symmetric padding)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring (same as label-linear)
    means = np.zeros(d, dtype=np.float64)
    stds = np.ones(d, dtype=np.float64)
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        means[j] = v.mean()
        stds[j] = v.std() or 1.0

    # Embedding lookup tables: T[j][byte] = (byte - mean_j) / std_j
    T = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        T[j] = ((np.arange(256, dtype=np.float32) - means[j]) / stds[j]).astype(np.float32)

    # Convert training data to embedded float sequences (n, d)
    X = T[np.arange(d), X_bytes.T].T  # shape (n, d)

    # Initialize weights
    # Conv: W_conv[H, K], b_conv[H]
    W_conv = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(H, dtype=np.float32)
    # FC: W_fc[H, C], b_fc[C]
    W_fc = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        # X_batch: (b, d)
        b = X_batch.shape[0]
        # Convolution with padding=1 (kernel 3)
        # Output: (b, H, d)
        conv_out = np.zeros((b, H, d), dtype=np.float32)
        for h in range(H):
            for k in range(K):
                shift = k - 1  # -1, 0, 1
                if shift == -1:
                    conv_out[:, h, 1:] += X_batch[:, :-1, None].transpose(0, 2, 1) * W_conv[h, k]
                elif shift == 0:
                    conv_out[:, h, :] += X_batch[:, :, None].transpose(0, 2, 1) * W_conv[h, k]
                else:  # shift == 1
                    conv_out[:, h, :-1] += X_batch[:, 1:, None].transpose(0, 2, 1) * W_conv[h, k]
        conv_out += b_conv[None, :, None]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time
        pooled = relu_out.max(axis=2)  # (b, H)
        # Linear
        logits = pooled @ W_fc + b_fc  # (b, C)
        return logits, pooled, relu_out, conv_out

    def backward(X_batch, y_batch, logits, pooled, relu_out, conv_out):
        b = X_batch.shape[0]
        # Softmax gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        grad_logits = probs / b  # (b, C)

        # FC gradients
        grad_W_fc = pooled.T @ grad_logits + L2 * W_fc  # (H, C)
        grad_b_fc = grad_logits.sum(axis=0)             # (C,)

        # Pooling gradient: max pool backward
        grad_pooled = grad_logits @ W_fc.T  # (b, H)
        # ReLU + max pool: gradient flows only to max positions
        grad_relu = np.zeros_like(relu_out)  # (b, H, d)
        max_indices = np.argmax(relu_out, axis=2)  # (b, H)
        for i in range(b):
            for h in range(H):
                grad_relu[i, h, max_indices[i, h]] = grad_pooled[i, h]

        # ReLU gradient
        grad_conv = grad_relu * (conv_out > 0)

        # Conv gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = grad_conv.sum(axis=(0, 2))  # (H,)

        # Input gradient (not needed for embedding since it's fixed)
        # But we need grad_W_conv
        for h in range(H):
            for k in range(K):
                shift = k - 1
                if shift == -1:
                    # X_batch[:, :-1] * grad_conv[:, h, 1:]
                    grad_W_conv[h, k] = np.sum(X_batch[:, :-1] * grad_conv[:, h, 1:])
                elif shift == 0:
                    grad_W_conv[h, k] = np.sum(X_batch * grad_conv[:, h, :])
                else:
                    grad_W_conv[h, k] = np.sum(X_batch[:, 1:] * grad_conv[:, h, :-1])
        grad_W_conv += L2 * W_conv

        return [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, pooled, relu_out, conv_out = forward(X_batch)
            grads = backward(X_batch, y_batch, logits, pooled, relu_out, conv_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E4E31 ("CNN1")
    # Format: int32 magic, d, H, C, K
    # float32 T[d][256]
    # float32 W_conv[H][K]
    # float32 b_conv[H]
    # float32 W_fc[H][C]
    # float32 b_fc[C]
    W_conv, b_conv, W_fc, b_fc = params
    header = struct.pack("<5i", 0x434E4E31, d, H, C, K)
    body = (
        T.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN with per-position z-scored embedding, kernel 3, 16 channels, global max pool, linear.
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || K != 3 || H != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *W_conv = T + (long)d * 256;
    const float *b_conv = W_conv + (long)H * K;
    const float *W_fc = b_conv + H;
    const float *b_fc = W_fc + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *embedded = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * H * d);
    float *pooled = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            embedded[j] = T[(long)j * 256 + xi[j]];
        }

        // Convolution (kernel 3, padding 1)
        for (int h = 0; h < H; h++) {
            for (int j = 0; j < d; j++) {
                float sum = b_conv[h];
                // k=0: shift -1
                if (j > 0) sum += embedded[j - 1] * W_conv[(long)h * K + 0];
                // k=1: shift 0
                sum += embedded[j] * W_conv[(long)h * K + 1];
                // k=2: shift +1
                if (j + 1 < d) sum += embedded[j + 1] * W_conv[(long)h * K + 2];
                conv_out[(long)h * d + j] = sum;
            }
        }

        // ReLU + Global Max Pooling
        for (int h = 0; h < H; h++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[(long)h * d + j];
                if (v > maxv) maxv = v;
            }
            pooled[h] = maxv > 0 ? maxv : 0;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int h = 0; h < H; h++) {
                sum += pooled[h] * W_fc[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(embedded); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```