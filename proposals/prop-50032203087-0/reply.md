```hypothesis
Family: label-conv1d (1D convolutional net with shared embeddings).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small 1D CNN with weight sharing across the 64 positions captures them translation-invariantly, unlike per-position linear models. The model has ~2.5k parameters (embedding 256x8, conv 16x8x3, linear 16x2) and runs in ~25k FLOPs/item.
Failure signal: Dev accuracy does not exceed label-linear by at least 1% (absolute).
```
```python
"""label-conv1d: 1D CNN with shared embedding for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256->8) -> Conv1d(8->16, kernel=3, padding=1) -> ReLU -> GlobalAvgPool -> Linear(16->2).
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x314E4E43 ('CNN1'), int32 d,E,C_out,K,C; float32 emb[256*E], W_conv[C_out*E*K], b_conv[C_out], W_lin[C_out*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 8          # embedding dimension
C_out = 16     # conv output channels
K = 3          # kernel size (odd)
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

def conv1d_forward(x, W, b):  # x: (B, L, E), W: (C_out, E, K), b: (C_out,)
    B, L, E = x.shape
    C_out, E, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    W_flat = W.reshape(C_out, -1)  # (C_out, E*K)
    out = np.zeros((B, L, C_out), dtype=np.float32)
    for i in range(L):
        window = x_pad[:, i:i+K, :].reshape(B, -1)  # (B, E*K)
        out[:, i, :] = window @ W_flat.T + b
    return out

def conv1d_backward(d_out, x, W):  # d_out: (B, L, C_out), x: (B, L, E), W: (C_out, E, K)
    B, L, E = x.shape
    C_out, E, K = W.shape
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    dW = np.zeros_like(W)
    db = d_out.sum(axis=(0,1))
    dx_pad = np.zeros_like(x_pad)
    W_flat = W.reshape(C_out, -1)
    for i in range(L):
        window = x_pad[:, i:i+K, :].reshape(B, -1)  # (B, E*K)
        d_out_i = d_out[:, i, :]                    # (B, C_out)
        dW += d_out_i.T @ window                    # (C_out, E*K)
        dx_pad[:, i:i+K, :] += (d_out_i @ W_flat).reshape(B, K, E)
    dx = dx_pad[:, pad:pad+L, :]
    return dx, dW.reshape(C_out, E, K), db

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # Xavier initialization
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (C_out, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(C_out, np.float32)
    W_lin = (rng.uniform(-1, 1, (C_out, C)) * math.sqrt(6.0 / C_out)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, 64) uint8
            y_batch = y[idx]          # (B,)
            B = len(idx)

            # Forward
            emb_x = emb[x_batch]      # (B, 64, E)
            conv = conv1d_forward(emb_x, W_conv, b_conv)  # (B, 64, C_out)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)  # (B, C_out)
            logits = pool @ W_lin + b_lin  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            d_logits = (probs / B).astype(np.float32)  # (B, C)

            # Backward linear
            d_W_lin = pool.T @ d_logits + L2 * W_lin
            d_b_lin = d_logits.sum(axis=0)
            d_pool = d_logits @ W_lin.T  # (B, C_out)

            # Backward pool (average)
            d_relu = d_pool[:, None, :] / 64.0  # (B, 1, C_out) broadcast to (B, 64, C_out)
            d_relu = np.repeat(d_relu, 64, axis=1)

            # Backward ReLU
            d_conv = d_relu * (conv > 0)

            # Backward conv
            d_emb_x, d_W_conv, d_b_conv = conv1d_backward(d_conv, emb_x, W_conv)
            d_W_conv += L2 * W_conv

            # Backward embedding (scatter-add)
            d_emb = np.zeros_like(emb)
            np.add.at(d_emb, x_batch.ravel(), d_emb_x.reshape(-1, E))

            grads = [d_emb, d_W_conv, d_b_conv, d_W_lin, d_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x314E4E43  # 'CNN1'
    header = struct.pack("<5i", magic, d, E, C_out, K, C)
    # Note: header has 5 ints after magic? Actually we need d, E, C_out, K, C -> 5 ints.
    # But struct.pack("<5i", ...) expects 5 ints. We have magic + 5 = 6 ints? Let's fix:
    # We'll pack magic, d, E, C_out, K, C -> 6 ints.
    header = struct.pack("<6i", magic, d, E, C_out, K, C)
    body = (emb.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte (class 0 or 1).
 * Weights format: magic 0x314E4E43, int32 d,E,C_out,K,C; float32 emb[256*E], W_conv[C_out*E*K], b_conv[C_out], W_lin[C_out*C], b_lin[C]. */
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
    if (nw < 24 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C_out = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24L + 4L * (256L * E + (long)C_out * E * K + C_out + (long)C_out * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256 * E;
    const float *b_conv = W_conv + (long)C_out * E * K;
    const float *W_lin = b_conv + C_out;
    const float *b_lin = W_lin + (long)C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc(64 * C_out * sizeof(float));
    float *pool = (float *)malloc(C_out * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + Conv1D with padding=1
        for (int c = 0; c < C_out; c++) {
            for (int p = 0; p < 64; p++) conv_out[p * C_out + c] = b_conv[c];
        }
        for (int p = 0; p < 64; p++) {
            unsigned char val = xi[p];
            const float *e = emb + val * E;
            // For each output channel, compute dot product over kernel positions -1,0,1
            for (int kk = 0; kk < K; kk++) {
                int src = p + kk - 1; // padding=1
                const float *e_src = (src >= 0 && src < 64) ? emb + xi[src] * E : NULL;
                for (int c = 0; c < C_out; c++) {
                    const float *w = W_conv + ((long)c * E + 0) * K + kk;
                    float sum = 0.0f;
                    for (int ee = 0; ee < E; ee++) {
                        float x_val = e_src ? e_src[ee] : 0.0f;
                        sum += x_val * w[ee * K];
                    }
                    conv_out[p * C_out + c] += sum;
                }
            }
        }

        // ReLU and accumulate for global average pooling
        for (int c = 0; c < C_out; c++) pool[c] = 0.0f;
        for (int p = 0; p < 64; p++) {
            for (int c = 0; c < C_out; c++) {
                float v = conv_out[p * C_out + c];
                if (v > 0.0f) pool[c] += v;
            }
        }
        for (int c = 0; c < C_out; c++) pool[c] /= 64.0f;

        // Linear layer
        for (int c = 0; c < C; c++) logits[c] = b_lin[c];
        for (int c = 0; c < C_out; c++) {
            float pc = pool[c];
            for (int cl = 0; cl < C; cl++) {
                logits[cl] += pc * W_lin[c * C + cl];
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool); free(logits);
    return 0;
}
```