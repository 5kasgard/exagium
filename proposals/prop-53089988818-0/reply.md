```hypothesis
Family: label-conv1d. A tiny 1D CNN with 8 filters of kernel size 3, ReLU, global max pooling, and a linear classifier. The convolution detects local anomalies (spikes, edges, frequency changes) while max pooling provides translation invariance. Normalization per position removes sinusoid amplitude/phase variability. With ~200 parameters it should be faster than label-linear and more accurate on this temporal task. Failure would show as dev accuracy <= label-linear or instruction count > 2x label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-2, 1e-4, 64, 100
NUM_FILTERS, KERNEL_SIZE = 8, 3
VALID_FRACTION = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # Split for validation (last 20%)
    split = int(n * (1 - VALID_FRACTION))
    X_tr, X_val = X_bytes[:split], X_bytes[split:]
    y_tr, y_val = y[:split], y[split:]
    n_tr = X_tr.shape[0]

    # Per-position normalization on training set
    X_tr_f = X_tr.astype(np.float32)
    mean = X_tr_f.mean(axis=0)
    std = X_tr_f.std(axis=0) + 1e-6
    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    # Convolution forward/backward helpers
    def conv_forward(x, W, b):  # x: (n, d), W: (F, K), b: (F,) -> (n, d, F)
        n, d = x.shape
        F, K = W.shape
        pad = K // 2
        x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
        out = np.zeros((n, d, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                out[:,:,f] += x_pad[:, k:k+d] * W[f, k]
            out[:,:,f] += b[f]
        return out

    def conv_backward(grad_out, x, W):  # grad_out: (n, d, F), x: (n, d)
        n, d = x.shape
        F, K = W.shape
        pad = K // 2
        x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
        grad_W = np.zeros_like(W)
        grad_b = np.zeros(F, dtype=np.float32)
        grad_x = np.zeros_like(x)
        for f in range(F):
            grad_b[f] = grad_out[:,:,f].sum()
            for k in range(K):
                grad_W[f, k] = (grad_out[:,:,f] * x_pad[:, k:k+d]).sum()
                grad_x += grad_out[:,:,f][:, None] * W[f, k]  # but need to align with padding
        # Actually compute grad_x properly:
        grad_x = np.zeros_like(x)
        for f in range(F):
            for k in range(K):
                grad_x += grad_out[:,:,f] * W[f, k]  # because padding was symmetric and we only take valid part? Wait, we used pad=1, kernel=3, so output length = input length. The gradient w.r.t input is convolution of grad_out with flipped kernel.
        # Let's do it correctly with loops for clarity (small sizes).
        grad_x = np.zeros_like(x)
        for f in range(F):
            for i in range(d):
                for k in range(K):
                    idx = i + k - pad
                    if 0 <= idx < d:
                        grad_x[:, i] += grad_out[:, idx, f] * W[f, k]
        return grad_x, grad_W, grad_b

    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X, training=True):
        Xn = normalize(X)
        conv = conv_forward(Xn, W_conv, b_conv)
        relu = np.maximum(conv, 0)
        pool = relu.max(axis=1)  # (n, F)
        logits = pool @ W_fc + b_fc
        return Xn, conv, relu, pool, logits

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)

    best_val_acc = -1
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            Xn, conv, relu, pool, logits = forward(xb)
            g = loss_grad(logits, yb)  # (B, C)
            # Backprop
            grad_pool = g @ W_fc.T  # (B, F)
            grad_W_fc = pool.T @ g + L2 * W_fc
            grad_b_fc = g.sum(axis=0)
            # ReLU grad
            grad_relu = np.zeros_like(relu)
            for i in range(NUM_FILTERS):
                grad_relu[:,:,i] = (relu[:,:,i] > 0) * grad_pool[:, i:i+1]
            # Conv grad
            grad_x, grad_W_conv, grad_b_conv = conv_backward(grad_relu, Xn, W_conv)
            grad_W_conv += L2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            # Adam update
            t = epoch * (n_tr // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        _, _, _, pool_val, logits_val = forward(X_val, training=False)
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on full data for best_epoch epochs
    W_conv, b_conv, W_fc, b_fc = best_params
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n_full = n
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_bytes[idx], y[idx]
            Xn, conv, relu, pool, logits = forward(xb)
            g = loss_grad(logits, yb)
            grad_pool = g @ W_fc.T
            grad_W_fc = pool.T @ g + L2 * W_fc
            grad_b_fc = g.sum(axis=0)
            grad_relu = np.zeros_like(relu)
            for i in range(NUM_FILTERS):
                grad_relu[:,:,i] = (relu[:,:,i] > 0) * grad_pool[:, i:i+1]
            grad_x, grad_W_conv, grad_b_conv = conv_backward(grad_relu, Xn, W_conv)
            grad_W_conv += L2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t = epoch * (n_full // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Final parameters
    W_conv, b_conv, W_fc, b_fc = params

    # Write weights.bin
    # Format: magic, d, F, K, C; then float32 arrays: mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *Wc   = ptr; ptr += F*K;
    const float *bc   = ptr; ptr += F;
    const float *Wfc  = ptr; ptr += F*C;
    const float *bfc  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // convolution with padding=1 (kernel=3)
        int pad = K/2;
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) sum += xn[idx] * Wc[f*K + kk];
                }
                conv[j*F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv[f];
            for (int j = 1; j < d; j++) {
                float v = conv[j*F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = bfc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wfc[f*C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```