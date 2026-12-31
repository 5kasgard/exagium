```hypothesis
Family: anocnn (1D CNN with 16 filters, kernel 5, global average pooling, linear head). 
Why: The data are 64-sample quantized sinusoids; local anomalies (spike, level shift, freq change) create distinctive local patterns that a small CNN can detect better than per-position linear models. Global pooling yields translation invariance for spike position.
Failure sign: Dev accuracy <= 0.9795 (featlog) or >5% slower than label-linear per item.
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
FILTERS = 16
KERNEL = 5
CLASSES = 2
MAGIC = 0x414E4F43  # "ANOC"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) * (8.0/255.0) - 4.0)

def sliding_window_view(x, window_shape, axis=1):
    # numpy's sliding_window_view (if not available, fallback)
    try:
        return np.lib.stride_tricks.sliding_window_view(x, window_shape, axis=axis)
    except AttributeError:
        # manual implementation for 1D
        n = x.shape[axis]
        w = window_shape
        shape = list(x.shape)
        shape[axis] = n - w + 1
        shape.insert(axis+1, w)
        strides = list(x.strides)
        strides.insert(axis+1, x.strides[axis])
        return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides, writeable=False)

def main():
    card = json.load(open(sys.argv[1]))
    # read training data
    train_bytes = records(sys.argv[2])
    X_bytes = np.frombuffer(b"".join(train_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and CLASSES == card["classes"]

    # dequantize
    X = dequantize(X_bytes)

    # per-position normalization
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X_norm = (X - mu) / sd

    # model parameters
    rng = np.random.default_rng(SEED)
    # conv weights: [FILTERS, KERNEL]
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # fc weights: [FILTERS, CLASSES]
    fc_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, CLASSES))).astype(np.float32)
    fc_b = np.zeros(CLASSES, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]  # (B, 64)
            yy = y[idx]

            # forward
            windows = sliding_window_view(x, KERNEL, axis=1)  # (B, 60, 5)
            conv_out = np.einsum('bpk,fk->bpf', windows, conv_w) + conv_b  # (B, 60, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (B, F)
            logits = pool_out @ fc_w + fc_b  # (B, C)

            # softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # backprop fc
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T  # (B, F)

            # backprop pooling (average)
            grad_relu = grad_pool[:, None, :] / 60.0  # (B, 1, F) -> broadcast to (B, 60, F)

            # backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backprop conv
            # conv_out = windows @ conv_w^T + conv_b
            # windows: (B, 60, 5), conv_w: (F, 5)
            # grad_conv_w = sum_b sum_p grad_conv[b,p,f] * windows[b,p,:]
            grad_conv_w = np.einsum('bpf,bpk->fk', grad_conv, windows) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # prepare norm_table for export: [d][256] float32
    # norm_table[pos][byte] = (dequantize(byte) - mu[pos]) / sd[pos]
    byte_vals = np.arange(256, dtype=np.float32)
    deq = byte_vals * (8.0/255.0) - 4.0
    norm_table = ((deq[None, :] - mu[:, None]) / sd[:, None]).astype(np.float32)  # (64, 256)

    # pack weights
    # header: magic, d, KERNEL, FILTERS, CLASSES
    header = struct.pack("<5i", MAGIC, d, KERNEL, FILTERS, CLASSES)
    # norm_table: d * 256 floats
    body = norm_table.tobytes()
    # conv_w: FILTERS * KERNEL
    body += conv_w.astype("<f4").tobytes()
    # conv_b: FILTERS
    body += conv_b.astype("<f4").tobytes()
    # fc_w: FILTERS * CLASSES
    body += fc_w.astype("<f4").tobytes()
    # fc_b: CLASSES
    body += fc_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * sizeof(float)
        + (size_t)F * K * sizeof(float)
        + (size_t)F * sizeof(float)
        + (size_t)F * C * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float *norm_table = ptr; ptr += d * 256;
    float *conv_w = ptr; ptr += F * K;
    float *conv_b = ptr; ptr += F;
    float *fc_w = ptr; ptr += F * C;
    float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute convolution + ReLU + global average pooling
        for (int f = 0; f < F; f++) pool[f] = 0.0f;

        for (int p = 0; p <= d - K; p++) { // 60 positions
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int byte_val = xi[p + kk];
                    float norm_val = norm_table[(p + kk) * 256 + byte_val];
                    acc += norm_val * conv_w[f * K + kk];
                }
                if (acc > 0) pool[f] += acc;
            }
        }
        for (int f = 0; f < F; f++) pool[f] /= 60.0f;

        // fully connected
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(pool); free(logits);
    return 0;
}
```