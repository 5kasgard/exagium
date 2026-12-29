```hypothesis
Family label-conv1d: a tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) on per-position z-scored bytes. Captures local temporal patterns (spikes, shifts, frequency changes) that linear per-position models miss. If dev accuracy does not exceed label-linear by >1%, the convolutional inductive bias is not helping for this anomaly type.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
H = 8          # number of conv filters
K = 5          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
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
    n = X_bytes.shape[0]
    
    # Per-position z-scoring on training set
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, d)
    X_norm = X_norm.astype(np.float32)
    
    rng = np.random.default_rng(SEED)
    
    # Initialize weights
    # Conv: (H, K)
    fan_in_conv, fan_out_conv = K, H
    limit_conv = math.sqrt(6.0 / (fan_in_conv + fan_out_conv))
    W_conv = rng.uniform(-limit_conv, limit_conv, (H, K)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    # Linear: (H, C)
    fan_in_lin, fan_out_lin = H, C
    limit_lin = math.sqrt(6.0 / (fan_in_lin + fan_out_lin))
    W_lin = rng.uniform(-limit_lin, limit_lin, (H, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    L = d - K + 1  # valid conv output length
    if L <= 0:
        # Fallback for very short sequences (should not happen for d=64)
        L = 1
        K = d
        W_conv = W_conv[:, :K]
    
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = len(idx)
            
            # Forward
            conv_out = np.zeros((B, H, L), np.float32)
            for h in range(H):
                for i in range(L):
                    conv_out[:, h, i] = np.dot(x[:, i:i+K], W_conv[h]) + b_conv[h]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=2)  # (B, H)
            scores = pool_out @ W_lin + b_lin  # (B, C)
            
            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            d_scores = probs / B  # (B, C)
            
            # Backward linear
            d_W_lin = pool_out.T @ d_scores + L2 * W_lin
            d_b_lin = d_scores.sum(axis=0)
            d_pool = d_scores @ W_lin.T  # (B, H)
            
            # Backward pooling (average)
            d_relu = d_pool[:, :, None] / L  # (B, H, 1) broadcast to (B, H, L)
            # Backward ReLU
            d_conv = d_relu * (conv_out > 0)
            # Backward conv
            d_W_conv = np.zeros_like(W_conv)
            d_b_conv = np.zeros_like(b_conv)
            for h in range(H):
                for i in range(L):
                    d_b_conv[h] += d_conv[:, h, i].sum()
                    for k in range(K):
                        d_W_conv[h, k] += np.dot(d_conv[:, h, i], x[:, i+k])
            d_W_conv += L2 * W_conv
            
            grads = [d_W_conv, d_b_conv, d_W_lin, d_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Export weights
    # Magic: 0x434F4E31 (ASCII 'CON1' little-endian)
    magic = 0x434F4E31
    header = struct.pack("<5i", magic, d, H, K, C)
    out = header
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += W_conv.astype(np.float32).tobytes()
    out += b_conv.astype(np.float32).tobytes()
    out += W_lin.astype(np.float32).tobytes()
    out += b_lin.astype(np.float32).tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K < 1 || K > d || H < 1) { fprintf(stderr, "bad weights params\n"); return 3; }
    int L = d - K + 1;
    long expected = 20 + 4L * ((long)d * 2 + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *W_conv = std + d;
    float *b_conv = W_conv + (long)H * K;
    float *W_lin = b_conv + H;
    float *b_lin = W_lin + (long)H * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * H * L);
    float *pool_out = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }
        
        // Conv + ReLU
        for (int h = 0; h < H; h++) {
            for (int i_pos = 0; i_pos < L; i_pos++) {
                float sum = b_conv[h];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[i_pos + kk] * W_conv[h * K + kk];
                }
                conv_out[h * L + i_pos] = sum > 0 ? sum : 0;
            }
        }
        
        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0;
            for (int i_pos = 0; i_pos < L; i_pos++) {
                sum += conv_out[h * L + i_pos];
            }
            pool_out[h] = sum / L;
        }
        
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int h = 0; h < H; h++) {
                sum += pool_out[h] * W_lin[h * C + c];
            }
            scores[c] = sum;
        }
        
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```