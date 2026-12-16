```hypothesis
The label-conv1d family uses a tiny 1D convolution (4 filters, kernel=3) on per-position z-scored bytes, followed by global max-pooling and a linear layer. Anomalies (spikes, level shifts, frequency changes) create local temporal signatures that convolution+max-pool captures better than per-position linear weights. If dev accuracy does not beat label-linear, the anomalies may be too global or the model capacity too small.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 4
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
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)   # (n, d)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # conv: (num_filters, kernel_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # linear: (NUM_FILTERS, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Convolution forward helper
    def conv_forward(x):   # x: (batch, d)
        batch = x.shape[0]
        out_len = d - KERNEL_SIZE + 1
        # (batch, out_len, num_filters)
        out = np.zeros((batch, out_len, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                out[:, :, f] += x[:, k:k+out_len] * W_conv[f, k]
            out[:, :, f] += b_conv[f]
        return np.maximum(out, 0)   # ReLU

    def loss_grad(logits, y_batch):
        # logits: (batch, C), y_batch: (batch,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        grad = probs / len(y_batch)   # (batch, C)
        loss = -np.log(np.maximum(probs[np.arange(len(y_batch)), y_batch] + 1e-12, 1e-12)).mean()
        return loss, grad

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            # forward
            conv_out = conv_forward(xb)          # (batch, out_len, NUM_FILTERS)
            pooled = conv_out.max(axis=1)        # (batch, NUM_FILTERS)
            logits = pooled @ W_lin + b_lin      # (batch, C)
            loss, g_logits = loss_grad(logits, yb)
            # backward
            g_pooled = g_logits @ W_lin.T        # (batch, NUM_FILTERS)
            g_W_lin = pooled.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)
            # backprop through max-pool
            g_conv = np.zeros_like(conv_out)
            max_idx = conv_out.argmax(axis=1)    # (batch, NUM_FILTERS)
            for b in range(len(yb)):
                for f in range(NUM_FILTERS):
                    g_conv[b, max_idx[b, f], f] = g_pooled[b, f]
            # backprop through ReLU
            g_conv[conv_out <= 0] = 0
            # backprop through conv
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    g_W_conv[f, k] = (xb[:, k:k+d-KERNEL_SIZE+1] * g_conv[:, :, f]).sum() + L2 * W_conv[f, k]
                g_b_conv[f] = g_conv[:, :, f].sum()
            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434F4E56 ("CONV")
    # int32: d, num_filters, kernel_size, C
    # float32: mu[d], sd[d]
    # float32: W_conv[num_filters, kernel_size], b_conv[num_filters]
    # float32: W_lin[num_filters, C], b_lin[C]
    magic = 0x434F4E56
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)d*4*2 + (long)F*K*4 + F*4 + (long)F*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *ptr = (const float *)(hd + 5);
    const float *mu = ptr; ptr += d;
    const float *sd = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_lin = ptr; ptr += F * C;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sd[j];
        // convolution + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += norm[t + kk] * W_conv[f * K + kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }
        // max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```