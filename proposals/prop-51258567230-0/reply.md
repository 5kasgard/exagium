```hypothesis
Family: label-conv1d (1D convolution + max pooling + linear).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes). A tiny 1D CNN with 8 filters of kernel 3 captures these efficiently; global max pooling aggregates the strongest responses. It adds only ~500 FLOPs/item over the linear baseline.  
Failure signal: If dev accuracy does not exceed label-linear by >0.5%, the extra capacity is not justified for this task.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3  # odd, padding = KERNEL_SIZE//2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Split: last 20% for tuning (not used for final training, but we could early-stop; here we just train on all)
    # We'll train on all data with fixed epochs.
    # Preprocess: dequantize to [-1, 1] (original range -4..4, quantized to 0..255)
    X = (X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0) / 4.0  # now in [-1, 1]
    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv: (num_filters, kernel_size)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (KERNEL_SIZE)), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32))
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # FC: (num_filters, C)
    W_fc = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    pad = KERNEL_SIZE // 2
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]           # (B, d)
            y_batch = y[idx]           # (B,)
            B = x_batch.shape[0]
            # Forward
            # Conv1D with padding
            x_pad = np.pad(x_batch, ((0,0), (pad, pad)), mode='constant')  # (B, d+2*pad)
            conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * W_conv[f, k]
            conv_out += b_conv
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling over time
            pool_out = relu_out.max(axis=1)  # (B, NUM_FILTERS)
            # FC
            logits = pool_out @ W_fc + b_fc  # (B, C)
            # Softmax cross-entropy loss and gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient on logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B
            # Backprop FC
            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (B, NUM_FILTERS)
            # Backprop max pooling: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=1)  # (B, NUM_FILTERS)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]
            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)
            # Backprop Conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                grad_b_conv[f] = grad_conv[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    grad_W_conv[f, k] = (grad_conv[:, :, f] * x_pad[:, k:k+d]).sum()
            grad_W_conv += L2 * W_conv
            # Adam update
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Write weights.bin
    # Format: magic, d, C, num_filters, kernel_size, then float32 arrays in order:
    # W_conv (num_filters * kernel_size), b_conv (num_filters), W_fc (num_filters * C), b_fc (C)
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    weight_bytes = header
    weight_bytes += W_conv.astype("<f4").tobytes()
    weight_bytes += b_conv.astype("<f4").tobytes()
    weight_bytes += W_fc.astype("<f4").tobytes()
    weight_bytes += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(weight_bytes)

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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_filters = hd[3], kernel_size = hd[4];
    if (C != 2 || d != 64 || num_filters != 8 || kernel_size != 3) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    int pad = kernel_size / 2;
    size_t expected = 20 + 4L * (num_filters * kernel_size + num_filters + num_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *ptr = (const float *)(wbuf + 20);
    const float *W_conv = ptr; ptr += num_filters * kernel_size;
    const float *b_conv = ptr; ptr += num_filters;
    const float *W_fc = ptr; ptr += num_filters * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(d * sizeof(float));
    float *conv_out = malloc(d * num_filters * sizeof(float));
    float *pool_out = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Dequantize to [-1,1]
        for (int j = 0; j < d; j++) {
            x_f[j] = (xi[j] / 255.0f * 8.0f - 4.0f) / 4.0f;
        }
        // Conv1D with padding
        for (int f = 0; f < num_filters; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += x_f[idx] * W_conv[f * kernel_size + kk];
                }
                conv_out[t * num_filters + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // Global max pooling
        for (int f = 0; f < num_filters; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * num_filters + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * W_fc[f * C + c];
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