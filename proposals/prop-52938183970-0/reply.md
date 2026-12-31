```hypothesis
Family: label-cnn1d (tiny 1D CNN). The anomalies (spike, level shift, frequency change) are local temporal patterns that convolutions detect efficiently. Two conv layers (8ch, k=5/3) + global pooling + linear give shift-invariant feature extraction with only 266 params. Expect higher dev accuracy than label-linear at similar CPU cost (~15k FLOPs/item). Failure mode: if anomalies are purely position-dependent (not shift-invariant), the pooling loses positional info and accuracy drops below linear.
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

C1_OUT, C1_K, C1_PAD = 8, 5, 2
C2_OUT, C2_K, C2_PAD = 8, 3, 1
CLASSES = 2
INPUT_LEN = 64
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    return ((x.astype(np.float32) - 127.5) / 127.5)[..., None]

def he_init(fan_in, shape):
    return (np.random.randn(*shape) * math.sqrt(2.0 / fan_in)).astype(np.float32)

def softmax_cross_entropy_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return (probs / N).astype(np.float32)

def conv1d_forward(x, W, b, kernel, padding):
    N, L, C_in = x.shape
    C_out = W.shape[0]
    x_pad = np.pad(x, ((0,0), (padding,padding), (0,0)), mode='constant')
    patches = sliding_window_view(x_pad, (kernel,), axis=1)
    patches_flat = patches.reshape(N*L, -1)
    W_flat = W.reshape(C_out, -1)
    out = patches_flat @ W_flat.T + b
    return out.reshape(N, L, C_out), (x, W, b, kernel, padding, patches_flat, W_flat)

def conv1d_backward(dout, cache):
    x, W, b, kernel, padding, patches_flat, W_flat = cache
    N, L, C_in = x.shape
    C_out = W.shape[0]
    dout_flat = dout.reshape(N*L, C_out)
    dW_flat = patches_flat.T @ dout_flat
    db = dout_flat.sum(axis=0)
    dpatches_flat = dout_flat @ W_flat
    dpatches = dpatches_flat.reshape(N, L, C_in, kernel)
    dx_pad = np.zeros((N, L + 2*padding, C_in), dtype=np.float32)
    for k in range(kernel):
        dx_pad[:, k:k+L, :] += dpatches[:, :, :, k]
    dx = dx_pad[:, padding:padding+L, :]
    return dx, dW_flat.reshape(C_out, C_in, kernel), db

def relu_forward(x):
    return np.maximum(x, 0, dtype=np.float32), x

def relu_backward(dout, cache):
    return dout * (cache > 0)

def global_avg_pool_forward(x):
    return x.mean(axis=1, dtype=np.float32), x.shape

def global_avg_pool_backward(dout, cache):
    N, L, C = cache
    return (dout[:, None, :] / L).astype(np.float32)

def linear_forward(x, W, b):
    return (x @ W.T + b).astype(np.float32), (x, W, b)

def linear_backward(dout, cache):
    x, W, b = cache
    dW = (dout.T @ x).astype(np.float32)
    db = dout.sum(axis=0, dtype=np.float32)
    dx = (dout @ W).astype(np.float32)
    return dx, dW, db

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == INPUT_LEN
    assert card["classes"] == CLASSES
    
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, INPUT_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    
    X = normalize(X_bytes)
    
    rng = np.random.default_rng(SEED)
    
    W1 = he_init(1*C1_K, (C1_OUT, 1, C1_K))
    b1 = np.zeros(C1_OUT, np.float32)
    W2 = he_init(C1_OUT*C2_K, (C2_OUT, C1_OUT, C2_K))
    b2 = np.zeros(C2_OUT, np.float32)
    W3 = he_init(C2_OUT, (CLASSES, C2_OUT))
    b3 = np.zeros(CLASSES, np.float32)
    
    params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            
            c1_out, c1_cache = conv1d_forward(x, W1, b1, C1_K, C1_PAD)
            r1_out, r1_cache = relu_forward(c1_out)
            c2_out, c2_cache = conv1d_forward(r1_out, W2, b2, C2_K, C2_PAD)
            r2_out, r2_cache = relu_forward(c2_out)
            pool_out, pool_cache = global_avg_pool_forward(r2_out)
            logits, lin_cache = linear_forward(pool_out, W3, b3)
            
            dlogits = softmax_cross_entropy_grad(logits, yy)
            
            dpool, dW3, db3 = linear_backward(dlogits, lin_cache)
            dr2 = global_avg_pool_backward(dpool, pool_cache)
            dc2 = relu_backward(dr2, r2_cache)
            dr1, dW2, db2 = conv1d_backward(dc2, c2_cache)
            dc1 = relu_backward(dr1, r1_cache)
            dx, dW1, db1 = conv1d_backward(dc1, c1_cache)
            
            grads = [dW1, db1, dW2, db2, dW3, db3]
            grads[0] += L2 * W1
            grads[2] += L2 * W2
            grads[4] += L2 * W3
            
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    out = struct.pack("<9i", MAGIC, INPUT_LEN, C1_OUT, C1_K, C1_PAD, C2_OUT, C2_K, C2_PAD, CLASSES)
    for arr in [W1, b1, W2, b2, W3, b3]:
        out += arr.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 36 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int input_len = hd[1];
    int C1_OUT = hd[2], C1_K = hd[3], C1_PAD = hd[4];
    int C2_OUT = hd[5], C2_K = hd[6], C2_PAD = hd[7];
    int CLASSES = hd[8];
    if (input_len != 64 || C1_OUT != 8 || C1_K != 5 || C1_PAD != 2 || C2_OUT != 8 || C2_K != 3 || C2_PAD != 1 || CLASSES != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    if (nw != 1100) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }
    
    float *weights = (float*)(hd + 9);
    float *W1 = weights;
    float *b1 = W1 + 40;
    float *W2 = b1 + 8;
    float *b2 = W2 + 192;
    float *W3 = b2 + 8;
    float *b3 = W3 + 16;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    float x_norm[64];
    float c1_pad[68];
    float c1_out[64][8];
    float c2_pad[66][8];
    float c2_out[64][8];
    float pool[8];
    float logits[2];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != input_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, input_len); return 3; }
        
        for (int j = 0; j < 64; j++) x_norm[j] = (xi[j] - 127.5f) / 127.5f;
        
        c1_pad[0] = c1_pad[1] = 0;
        for (int j = 0; j < 64; j++) c1_pad[2+j] = x_norm[j];
        c1_pad[66] = c1_pad[67] = 0;
        
        for (int c = 0; c < 8; c++) {
            float bias = b1[c];
            const float *w = W1 + c * 5;
            for (int j = 0; j < 64; j++) {
                float sum = bias;
                for (int kk = 0; kk < 5; kk++) sum += c1_pad[j + kk] * w[kk];
                c1_out[j][c] = sum > 0 ? sum : 0;
            }
        }
        
        for (int ch = 0; ch < 8; ch++) c2_pad[0][ch] = 0;
        for (int j = 0; j < 64; j++) for (int ch = 0; ch < 8; ch++) c2_pad[1+j][ch] = c1_out[j][ch];
        for (int ch = 0; ch < 8; ch++) c2_pad[65][ch] = 0;
        
        for (int c = 0; c < 8; c++) {
            float bias = b2[c];
            const float *w = W2 + c * 24;
            for (int j = 0; j < 64; j++) {
                float sum = bias;
                for (int ic = 0; ic < 8; ic++) {
                    for (int kk = 0; kk < 3; kk++) sum += c2_pad[j + kk][ic] * w[ic*3 + kk];
                }
                c2_out[j][c] = sum > 0 ? sum : 0;
            }
        }
        
        for (int c = 0; c < 8; c++) {
            float sum = 0;
            for (int j = 0; j < 64; j++) sum += c2_out[j][c];
            pool[c] = sum / 64.0f;
        }
        
        for (int cl = 0; cl < 2; cl++) {
            float sum = b3[cl];
            const float *w = W3 + cl * 8;
            for (int c = 0; c < 8; c++) sum += pool[c] * w[c];
            logits[cl] = sum;
        }
        
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```