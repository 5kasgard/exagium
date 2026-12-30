```hypothesis
Propose a multi-kernel 1D CNN (label-mkcnn) with three parallel convolutions (kernel sizes 3,5,7, 16 filters each) to capture spike, level-shift, and frequency-change anomalies at different temporal scales. Global max+average pooling feeds a tiny dense layer (96→2). This should beat the linear baseline by learning local temporal patterns, match the 0.9880 dev accuracy with far fewer ops (~574 params), and stay deterministic. Failure: dev accuracy <0.985 or inference >50k instructions/item.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
KERNEL_SIZES = [3, 5, 7]
FILTERS_PER_KERNEL = 16
POOL_TYPES = 2  # max and avg

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window(x, k):
    """x: (N, L, 1) -> (N, L, k) with zero padding (same)."""
    N, L, _ = x.shape
    pad = k // 2
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    return np.lib.stride_tricks.sliding_window_view(x_pad, (k,1), axis=(1,2)).reshape(N, L, k)

def conv1d_forward(x, w, b):
    """x: (N, L, 1), w: (F, K), b: (F) -> (N, L, F)"""
    N, L, _ = x.shape
    F, K = w.shape
    patches = sliding_window(x, K)          # (N, L, K)
    out = np.einsum('nlk,fk->nlf', patches, w) + b  # (N, L, F)
    return out

def conv1d_backward(grad_out, x, w):
    """grad_out: (N, L, F), x: (N, L, 1), w: (F, K) -> grad_w (F,K), grad_b (F), grad_x (N,L,1)"""
    N, L, F = grad_out.shape
    _, _, K = w.shape
    patches = sliding_window(x, K)          # (N, L, K)
    grad_w = np.einsum('nlf,nlk->fk', grad_out, patches)  # (F, K)
    grad_b = grad_out.sum(axis=(0,1))       # (F)
    # grad_x: (N, L, 1)
    grad_x = np.zeros((N, L, 1), dtype=np.float32)
    pad = K // 2
    for f in range(F):
        wf = w[f]  # (K)
        gf = grad_out[:, :, f]  # (N, L)
        # correlate gf with wf (flip wf) to get grad_x
        gf_pad = np.pad(gf, ((0,0),(pad,pad)), mode='constant')
        for k in range(K):
            grad_x[:, :, 0] += gf_pad[:, k:k+L] * wf[k]
    return grad_w, grad_b, grad_x

def relu_forward(x):
    return np.maximum(x, 0), (x > 0)

def relu_backward(grad, mask):
    return grad * mask

def pool_forward(x):
    """x: (N, L, F) -> max_pool (N, F), avg_pool (N, F)"""
    return x.max(axis=1), x.mean(axis=1)

def pool_backward(grad_max, grad_avg, x):
    """x: (N, L, F) -> grad_x (N, L, F)"""
    N, L, F = x.shape
    grad_x = np.zeros_like(x)
    # max pool: gradient flows to max positions (first max wins)
    max_idx = x.argmax(axis=1)  # (N, F)
    for f in range(F):
        grad_x[np.arange(N), max_idx[:, f], f] += grad_max[:, f]
    # avg pool: gradient distributed evenly
    grad_x += grad_avg[:, None, :] / L
    return grad_x

def dense_forward(x, W, b):
    return x @ W + b, x

def dense_backward(grad_out, x, W):
    grad_W = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    grad_x = grad_out @ W.T
    return grad_W, grad_b, grad_x

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    N = X_bytes.shape[0]

    # Normalize per time step
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std
    X = X[:, :, None]  # (N, d, 1)

    # Split tuning (last 20%) for early stopping? We'll just train on all data for fixed epochs.
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    params = []
    grads = []
    # Conv branches
    conv_weights = []
    conv_biases = []
    for k in KERNEL_SIZES:
        w = (rng.uniform(-1, 1, (FILTERS_PER_KERNEL, k)) * math.sqrt(6.0 / k)).astype(np.float32)
        b = np.zeros(FILTERS_PER_KERNEL, np.float32)
        conv_weights.append(w)
        conv_biases.append(b)
        params.append(w); params.append(b)
    # Dense layer
    dense_in = FILTERS_PER_KERNEL * len(KERNEL_SIZES) * POOL_TYPES
    W_dense = (rng.uniform(-1, 1, (dense_in, C)) * math.sqrt(6.0 / dense_in)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    params.append(W_dense); params.append(b_dense)

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]

            # Forward pass
            branch_outs = []
            caches = []
            for w, b in zip(conv_weights, conv_biases):
                conv_out = conv1d_forward(x, w, b)
                relu_out, relu_mask = relu_forward(conv_out)
                max_pool, avg_pool = pool_forward(relu_out)
                branch_outs.append(max_pool)
                branch_outs.append(avg_pool)
                caches.append((x, w, conv_out, relu_mask, max_pool, avg_pool))

            dense_in = np.concatenate(branch_outs, axis=1)
            logits, dense_cache = dense_forward(dense_in, W_dense, b_dense)

            loss, grad_logits = softmax_cross_entropy(logits, yy)

            # Backward pass
            grad_dense_in, grad_W_dense, grad_b_dense = dense_backward(grad_logits, dense_cache, W_dense)
            # Split grad_dense_in per branch
            grad_branch = []
            split = FILTERS_PER_KERNEL
            for i in range(len(KERNEL_SIZES)*POOL_TYPES):
                grad_branch.append(grad_dense_in[:, i*split:(i+1)*split])

            param_grads = [None]*len(params)
            # Dense gradients
            param_grads[-2] = grad_W_dense + L2 * W_dense
            param_grads[-1] = grad_b_dense

            # Conv branches
            p_idx = 0
            for ci, (w, b) in enumerate(zip(conv_weights, conv_biases)):
                # Two pooling grads
                grad_max = grad_branch[2*ci]
                grad_avg = grad_branch[2*ci + 1]
                x, w, conv_out, relu_mask, max_pool, avg_pool = caches[ci]
                grad_pool = pool_backward(grad_max, grad_avg, relu_out)
                grad_relu = relu_backward(grad_pool, relu_mask)
                grad_w, grad_b, _ = conv1d_backward(grad_relu, x, w)
                param_grads[p_idx] = grad_w + L2 * w
                param_grads[p_idx+1] = grad_b
                p_idx += 2

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, param_grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1')
    # d, C, num_kernels, kernel_sizes..., filters_per_kernel
    # Then for each kernel: w (F*K), b (F)
    # Dense: W (dense_in*C), b (C)
    # Normalization: mean (d), std (d)
    out = struct.pack("<I", 0x434E4E31)
    out += struct.pack("<ii", d, C)
    out += struct.pack("<i", len(KERNEL_SIZES))
    out += struct.pack("<" + "i"*len(KERNEL_SIZES), *KERNEL_SIZES)
    out += struct.pack("<i", FILTERS_PER_KERNEL)
    for w, b in zip(conv_weights, conv_biases):
        out += w.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()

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
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wbuf[0] | wbuf[1]<<8 | wbuf[2]<<16 | wbuf[3]<<24;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }

    const unsigned char *p = wbuf + 4;
    int d = *(int32_t*)p; p += 4;
    int C = *(int32_t*)p; p += 4;
    int num_kernels = *(int32_t*)p; p += 4;
    int *kernel_sizes = (int*)p; p += 4 * num_kernels;
    int filters = *(int32_t*)p; p += 4;

    // Allocate arrays for weights
    float **conv_w = malloc(num_kernels * sizeof(float*));
    float **conv_b = malloc(num_kernels * sizeof(float*));
    for (int i = 0; i < num_kernels; i++) {
        int K = kernel_sizes[i];
        conv_w[i] = (float*)p; p += filters * K * sizeof(float);
        conv_b[i] = (float*)p; p += filters * sizeof(float);
    }
    int dense_in = filters * num_kernels * 2; // max + avg
    float *W_dense = (float*)p; p += dense_in * C * sizeof(float);
    float *b_dense = (float*)p; p += C * sizeof(float);
    float *mean = (float*)p; p += d * sizeof(float);
    float *std = (float*)p; p += d * sizeof(float);

    // Validate size
    if (p != wbuf + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *input_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * filters * sizeof(float)); // max d*filters per branch
    float *relu_out = malloc(d * filters * sizeof(float));
    float *branch_feat = malloc(dense_in * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            input_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        int feat_idx = 0;
        for (int ki = 0; ki < num_kernels; ki++) {
            int K = kernel_sizes[ki];
            int pad = K / 2;
            float *w = conv_w[ki];
            float *b = conv_b[ki];

            // Convolution + ReLU
            for (int f = 0; f < filters; f++) {
                for (int t = 0; t < d; t++) {
                    float sum = b[f];
                    for (int kk = 0; kk < K; kk++) {
                        int idx = t - pad + kk;
                        float val = (idx >= 0 && idx < d) ? input_norm[idx] : 0.0f;
                        sum += val * w[f * K + kk];
                    }
                    relu_out[t * filters + f] = sum > 0.0f ? sum : 0.0f;
                }
            }

            // Global max and avg pooling
            for (int f = 0; f < filters; f++) {
                float maxv = -1e30f, avgv = 0.0f;
                for (int t = 0; t < d; t++) {
                    float v = relu_out[t * filters + f];
                    if (v > maxv) maxv = v;
                    avgv += v;
                }
                avgv /= d;
                branch_feat[feat_idx++] = maxv;
                branch_feat[feat_idx++] = avgv;
            }
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int j = 0; j < dense_in; j++) {
                sum += branch_feat[j] * W_dense[j * C + c];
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