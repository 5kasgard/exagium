```hypothesis
Family: label-conv1d. A tiny 1D CNN (kernel=3, 4 channels) with per-position z-scoring, global average pooling, and a linear head. It captures local temporal patterns (spikes, frequency shifts) that per-byte linear models miss, while adding only ~150 float32 weights and ~64*3*4 multiply-adds per item. If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 3          # kernel size
H = 4          # number of channels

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
    C = card["classes"]
    d = X.shape[1]
    assert d == 64
    rng = np.random.default_rng(SEED)

    # Per-position z-scoring
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std   # (n, d)

    # Initialize weights
    conv_weight = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_bias = np.zeros(H, np.float32)
    fc_weight = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_bias = np.zeros(C, np.float32)

    params = [conv_weight, conv_bias, fc_weight, fc_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx]          # (B, d)
            y_batch = y[idx]               # (B,)
            B = x_batch.shape[0]
            out_len = d - K + 1

            # Forward: convolution + ReLU
            conv_out = np.zeros((B, out_len, H), np.float32)
            for h in range(H):
                w = conv_weight[h]
                b = conv_bias[h]
                for k in range(K):
                    conv_out[:, :, h] += x_batch[:, k:k+out_len] * w[k]
                conv_out[:, :, h] += b
            relu_out = np.maximum(conv_out, 0)

            # Global average pooling
            pooled = relu_out.mean(axis=1)                 # (B, H)

            # Linear layer
            logits = pooled @ fc_weight + fc_bias          # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = probs / B                        # (B, C)

            # Backward through linear
            grad_fc_weight = pooled.T @ grad_logits + L2 * fc_weight
            grad_fc_bias = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_weight.T        # (B, H)

            # Backward through pooling (average)
            grad_relu = grad_pooled[:, None, :] / out_len  # (B, 1, H)

            # Backward through ReLU
            grad_conv = grad_relu * (conv_out > 0)         # (B, out_len, H)

            # Backward through convolution
            grad_conv_weight = np.zeros((H, K), np.float32)
            grad_conv_bias = np.zeros(H, np.float32)
            for h in range(H):
                grad_conv_bias[h] = grad_conv[:, :, h].sum()
                for k in range(K):
                    grad_conv_weight[h, k] = (x_batch[:, k:k+out_len] * grad_conv[:, :, h]).sum()
            grad_conv_weight += L2 * conv_weight

            grads = [grad_conv_weight, grad_conv_bias, grad_fc_weight, grad_fc_bias]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, K, H, C; mean[d], std[d]; conv_weight[H*K], conv_bias[H]; fc_weight[H*C], fc_bias[C]
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, K, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_weight.astype("<f4").tobytes()
    out += conv_bias.astype("<f4").tobytes()
    out += fc_weight.astype("<f4").tobytes()
    out += fc_bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || K != 3 || H != 4 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)(d * 2 + H * K + H + H * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 20);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_weight = ptr; ptr += H * K;
    float *conv_bias = ptr; ptr += H;
    float *fc_weight = ptr; ptr += H * C;
    float *fc_bias = ptr; ptr += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * H * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        int out_len = d - K + 1;
        for (int h = 0; h < H; h++) {
            float bias = conv_bias[h];
            for (int t = 0; t < out_len; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[t + kk] * conv_weight[h * K + kk];
                }
                conv_out[t * H + h] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                sum += conv_out[t * H + h];
            }
            pooled[h] = sum / out_len;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_bias[c];
            for (int h = 0; h < H; h++) {
                sum += pooled[h] * fc_weight[h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```