```hypothesis
Family: label-cnn1d (1D CNN with global pooling). The anomaly types (spike, level shift, frequency change) are local or global temporal patterns that a linear per-byte model cannot capture well. A small 1D CNN with kernel size 5, 8 filters, ReLU, and global average pooling learns translation-invariant feature detectors for such patterns. The model has ~66 parameters, so inference is fast (a few hundred FLOPs/item). If dev accuracy does not exceed label-linear by >1%, the extra non-linearity is not justified for this task.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 64 bytes -> scale to float -> global z-score -> Conv1D(8 filters, kernel=5, pad=2) -> ReLU -> GlobalAvgPool -> Dense(2).
Deterministic (seed 1), single thread, Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, C, F, K; float32 mean, std; conv_w[F][K], conv_b[F]; dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
F, K = 8, 5  # filters, kernel size
PAD = K // 2
MAGIC = 0x434E4E31  # 'CNN1'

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
    d = X_bytes.shape[1]
    assert d == 64 and C == 2

    # Convert bytes to float in original scale: (x/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Global normalization over all training samples and positions
    mean = X.mean()
    std = X.std() or 1.0
    X = (X - mean) / std  # shape (n, d)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_w: (F, K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # dense_w: (F, C)
    dense_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # Conv1D with padding
        # We'll implement as im2col for simplicity (small sizes)
        # x_pad: (B, d + 2*PAD)
        x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
        # out_conv: (B, d, F)
        out_conv = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                out_conv[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
            out_conv[:, :, f] += conv_b[f]
        # ReLU
        out_relu = np.maximum(out_conv, 0)
        # Global average pooling over time
        pooled = out_relu.mean(axis=1)  # (B, F)
        # Dense
        logits = pooled @ dense_w + dense_b  # (B, C)
        return logits, pooled, out_relu, x_pad

    def softmax_grad(logits, y):
        # logits: (B, C), y: (B,)
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, out_relu, x_pad = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (B, C)

            # Dense gradients
            g_dense_w = pooled.T @ g_logits + L2 * dense_w  # (F, C)
            g_dense_b = g_logits.sum(axis=0)                # (C,)

            # Backprop through pooling: g_pooled = g_logits @ dense_w.T  (B, F)
            g_pooled = g_logits @ dense_w.T
            # Backprop through global average pooling: g_out_relu = g_pooled[:, None, :] / d  (B, d, F)
            g_out_relu = g_pooled[:, None, :] / d
            # ReLU gradient
            g_out_conv = g_out_relu * (out_conv > 0)

            # Conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_out_conv.sum(axis=(0,1))  # (F,)
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (x_pad[:, k:k+d] * g_out_conv[:, :, f]).sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", MAGIC, d, C, F, K)
    out += struct.pack("<2f", mean, std)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434E4E31, d, C, F, K; float32 mean, std;
 *   conv_w[F][K], conv_b[F]; dense_w[F][C], dense_b[C]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + 2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 20);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    float *conv_w = ptr; ptr += F * K;
    float *conv_b = ptr; ptr += F;
    float *dense_w = ptr; ptr += F * C;
    float *dense_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(d * sizeof(float));
    float *x_pad = malloc((d + 2*PAD) * sizeof(float));
    float *out_conv = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to normalized floats
        for (int j = 0; j < d; j++) {
            float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
            x_f[j] = (val - mean) / std;
        }

        // Pad
        memset(x_pad, 0, (d + 2*PAD) * sizeof(float));
        memcpy(x_pad + PAD, x_f, d * sizeof(float));

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_pad[t + kk] * w[kk];
                }
                out_conv[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += out_conv[t * F + f];
            pooled[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(x_f); free(x_pad); free(out_conv); free(pooled); free(logits);
    return 0;
}
```