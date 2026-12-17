```hypothesis
Family: label-cnn1d (1D CNN with 16 filters, kernel 5, global max pooling, linear head).
Why: Anomalies are local temporal disruptions (spikes, frequency shifts) in 64-sample sinusoids; convolution with weight sharing captures translation-invariant patterns better than per-byte linear model, while global max pooling aggregates evidence across time. Only ~130 parameters, ~5k FLOPs/item.
Failure signal: Dev accuracy <= label-linear (majority baseline ~0.9, linear likely ~0.95), or CPU cost >2x linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
C_OUT = 16
KERNEL = 5
PADDING = 2  # (KERNEL-1)//2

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
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (N, 64)
    X = X[:, :, None]  # (N, 64, 1)
    N = X.shape[0]

    # He initialization for ReLU
    fan_in = KERNEL  # in_channels=1
    W_conv = (rng.normal(0, math.sqrt(2.0 / fan_in), (C_OUT, 1, KERNEL))).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    W_dense = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C))).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]  # (B, 64, 1)
            yy = y[idx]
            B = x.shape[0]

            # Pad
            x_pad = np.pad(x, ((0,0),(PADDING,PADDING),(0,0)), mode='constant')  # (B, 64+4, 1)

            # Conv forward
            conv_out = np.zeros((B, 64, C_OUT), np.float32)
            for f in range(C_OUT):
                w = W_conv[f, 0]  # (KERNEL,)
                for t_pos in range(64):
                    conv_out[:, t_pos, f] = b_conv[f] + np.dot(x_pad[:, t_pos:t_pos+KERNEL, 0], w)

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pool over time
            pool = np.max(relu_out, axis=1)  # (B, C_OUT)

            # Dense
            logits = pool @ W_dense + b_dense  # (B, C)

            # Softmax cross entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # Backprop dense
            grad_W_dense = pool.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_dense.T  # (B, C_OUT)

            # Backprop max pool
            grad_relu = np.zeros_like(relu_out)
            max_pos = np.argmax(relu_out, axis=1)  # (B, C_OUT)
            for b in range(B):
                for f in range(C_OUT):
                    grad_relu[b, max_pos[b, f], f] = grad_pool[b, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(C_OUT):
                for k in range(KERNEL):
                    grad_W_conv[f, 0, k] = np.sum(x_pad[:, k:k+64, 0] * grad_conv[:, :, f]) + L2 * W_conv[f, 0, k]
                grad_b_conv[f] = np.sum(grad_conv[:, :, f])

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, KERNEL, C_OUT, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], kernel = hd[2], C_out = hd[3], C = hd[4];
    int padding = (kernel - 1) / 2;
    if (C < 1 || C > 256 || kernel != 5 || padding != 2 || d != 64) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 20L + 4L * ((long)C_out * kernel + C_out + (long)C_out * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *W_conv = ptr; ptr += C_out * kernel;
    const float *b_conv = ptr; ptr += C_out;
    const float *W_dense = ptr; ptr += C_out * C;
    const float *b_dense = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc(64 * C_out * sizeof(float));
    float *pool = (float *)malloc(C_out * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float input[64];
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - 127.5f) / 127.5f;
        }

        for (int f = 0; f < C_out; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < 64; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = t + kk - padding;
                    if (idx >= 0 && idx < 64) {
                        sum += input[idx] * W_conv[f * kernel + kk];
                    }
                }
                if (sum < 0) sum = 0;
                conv_out[t * C_out + f] = sum;
                if (sum > max_val) max_val = sum;
            }
            pool[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < C_out; f++) {
                sum += pool[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pool);
    free(logits);
    return 0;
}
```