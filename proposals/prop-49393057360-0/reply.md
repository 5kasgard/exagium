```hypothesis
Family: label-tinyconv (tiny 3x3 conv + global pooling + linear).
Why: Optdigits 8x8 pixels have strong local spatial structure (strokes, loops); weight-sharing conv captures this with far fewer params than label-linear's per-pixel tables, and global pooling gives translation invariance.
Failure: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear (~10k Ir/item).
```
```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 16
KERNEL_SIZE = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n = X.shape[0]
    
    # Per-pixel normalization (ordinal)
    X_f = X.astype(np.float32)
    mean = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_f - mean) / std
    
    # Reshape to images and precompute 3x3 patches with padding=1
    X_img = X_norm.reshape(n, 1, 8, 8)
    padded = np.pad(X_img, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
    patches = sliding_window_view(padded, (3,3), axis=(2,3)).reshape(n, 64, 9)
    
    # Initialize weights
    rng = np.random.default_rng(SEED)
    fan_in_conv = KERNEL_SIZE * KERNEL_SIZE
    fan_out_conv = NUM_FILTERS
    lim_conv = math.sqrt(6.0 / (fan_in_conv + fan_out_conv))
    conv_w = rng.uniform(-lim_conv, lim_conv, (NUM_FILTERS, 1, KERNEL_SIZE, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    
    fan_in_fc = NUM_FILTERS
    fan_out_fc = C
    lim_fc = math.sqrt(6.0 / (fan_in_fc + fan_out_fc))
    fc_w = rng.uniform(-lim_fc, lim_fc, (NUM_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    conv_w_flat = conv_w.reshape(NUM_FILTERS, 9)
    
    def forward_batch(x_patches):
        conv_out = x_patches @ conv_w_flat.T + conv_b
        conv_out = np.maximum(conv_out, 0)
        pooled = conv_out.mean(axis=1)
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out
    
    def softmax_grad(logits, y_idx):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = patches[idx]
            y_batch = y[idx]
            
            logits, pooled, conv_out = forward_batch(x_batch)
            grad_logits = softmax_grad(logits, y_batch)
            
            grad_fc_w = pooled.T @ grad_logits
            grad_fc_b = grad_logits.sum(axis=0)
            
            grad_pooled = grad_logits @ fc_w.T
            grad_conv_out = grad_pooled[:, None, :] / 64.0
            grad_conv_out *= (conv_out > 0)
            
            x_flat = x_batch.reshape(-1, 9)
            g_flat = grad_conv_out.reshape(-1, NUM_FILTERS)
            grad_conv_w_flat = x_flat.T @ g_flat
            grad_conv_w = grad_conv_w_flat.T.reshape(NUM_FILTERS, 1, 3, 3)
            grad_conv_b = grad_conv_out.sum(axis=(0,1))
            
            grad_conv_w += L2 * conv_w
            grad_fc_w += L2 * fc_w
            
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # Save weights
    magic = 0x564E4F43  # "CONV"
    hdr = struct.pack("<5I", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    out = hdr
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x564E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 10 || F != 16 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + (64+64 + F*K*K + F + F*C + C) * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += 64;
    float *std = ptr; ptr += 64;
    float *conv_w = ptr; ptr += F * K * K;
    float *conv_b = ptr; ptr += F;
    float *fc_w = ptr; ptr += F * C;
    float *fc_b = ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float padded[100];
    float conv_out[64 * 16];
    float pooled[16];
    float logits[10];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        
        memset(padded, 0, sizeof(padded));
        for (int idx = 0; idx < 64; idx++) {
            int r = idx / 8, c = idx % 8;
            padded[(r+1)*10 + (c+1)] = (xi[idx] - mean[idx]) / std[idx];
        }
        
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            const float *kw = conv_w + f * 9;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = bias;
                    for (int kr = 0; kr < 3; kr++) {
                        for (int kc = 0; kc < 3; kc++) {
                            sum += padded[(r+kr)*10 + (c+kc)] * kw[kr*3 + kc];
                        }
                    }
                    conv_out[(r*8 + c)*F + f] = sum > 0 ? sum : 0;
                }
            }
        }
        
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int s = 0; s < 64; s++) sum += conv_out[s*F + f];
            pooled[f] = sum / 64.0f;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f*C + c];
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```