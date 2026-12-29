```hypothesis
Family: feat-cnn (small 1D CNN with global max pooling). The anomaly types (spike, level shift, frequency change) create local or global pattern changes that a convolutional layer can detect. A tiny CNN with 8 filters of size 3 captures local irregularities; global max pooling summarizes the most activated feature per filter, giving shift-invariant detection. This should beat label-linear (per-byte linear) by modeling temporal interactions, while staying cheap: ~8*3*64 + 8*2 ~ 1.5k multiply-adds per item. If dev accuracy is not above 0.98, the model is too weak for this task.
```

```python
"""feat-cnn: 1D CNN (8 filters, kernel 3) + global max pool + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights in custom binary format."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
IN_CH, OUT_CH, KERNEL = 1, 8, 3
PADDING = 1  # keep length 64
NUM_CLASSES = 2
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def he_init(fan_in):
    return np.random.default_rng(SEED).normal(0, math.sqrt(2.0 / fan_in)).astype(np.float32)

def xavier_init(fan_in, fan_out):
    return np.random.default_rng(SEED).uniform(-1, 1, (fan_in, fan_out)).astype(np.float32) * math.sqrt(6.0 / (fan_in + fan_out))

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2

    # Normalize input to zero mean, unit variance over entire training set
    X = X_bytes.astype(np.float32)
    mean = X.mean()
    std = X.std() or 1.0
    X = (X - mean) / std
    X = X.reshape(n, 1, d)  # (N, C, L)

    # Split 80/20 for validation (last 20% in file order)
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (OUT_CH, IN_CH, KERNEL)).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    fc_w = xavier_init(OUT_CH, NUM_CLASSES).T  # (C, H)
    fc_b = np.zeros(NUM_CLASSES, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x, training=True):
        # x: (B, 1, 64)
        B = x.shape[0]
        # Conv1d with padding=1
        x_pad = np.pad(x, ((0,0),(0,0),(PADDING,PADDING)), mode='constant')
        out = np.zeros((B, OUT_CH, d), np.float32)
        for c_out in range(OUT_CH):
            for c_in in range(IN_CH):
                w = conv_w[c_out, c_in]
                for i in range(d):
                    out[:, c_out, i] += np.dot(x_pad[:, c_in, i:i+KERNEL], w)
        out += conv_b.reshape(1, -1, 1)
        h = np.maximum(out, 0)  # ReLU
        # Global max pool over length
        pooled = h.max(axis=2)  # (B, OUT_CH)
        logits = pooled @ fc_w + fc_b  # (B, C)
        return logits, h, pooled

    def loss_grad(logits, y):
        # logits (B, C), y (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    def backward(x, h, pooled, grad_logits):
        # x: (B,1,64), h: (B,OUT_CH,64), pooled: (B,OUT_CH), grad_logits: (B,C)
        B = x.shape[0]
        # FC gradients
        grad_fc_w = pooled.T @ grad_logits  # (H, C)
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w.T  # (B, H)
        # ReLU mask
        grad_h = grad_pooled[:, :, None] * (h > 0)  # (B, H, 64)
        # Conv gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        x_pad = np.pad(x, ((0,0),(0,0),(PADDING,PADDING)), mode='constant')
        for c_out in range(OUT_CH):
            for c_in in range(IN_CH):
                for i in range(d):
                    grad_conv_w[c_out, c_in] += np.dot(grad_h[:, c_out, i], x_pad[:, c_in, i:i+KERNEL])
            grad_conv_b[c_out] = grad_h[:, c_out, :].sum()
        # L2 regularization
        grad_conv_w += L2 * conv_w
        grad_fc_w += L2 * fc_w
        return [grad_conv_w, grad_conv_b, grad_fc_w.T, grad_fc_b]

    def accuracy(logits, y):
        return (logits.argmax(axis=1) == y).mean()

    # Adam
    t = 0
    best_val_acc = -1
    best_params = None
    best_epoch = 0
    n_train = X_train.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, h, pooled = forward(xb)
            grad_logits = loss_grad(logits, yb)
            grads = backward(xb, h, pooled, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        val_logits, _, _ = forward(X_val)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
    print(f"Best epoch {best_epoch}, val acc {best_val_acc:.4f}", file=sys.stderr)

    # Retrain on full dataset for best_epoch+1 epochs
    params = [np.zeros_like(p) for p in best_params]  # re-initialize
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, h, pooled = forward(xb)
            grad_logits = loss_grad(logits, yb)
            grads = backward(xb, h, pooled, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    conv_w, conv_b, fc_w, fc_b = params
    fc_w = fc_w.T  # back to (C, H)

    # Write weights.bin
    # Format: magic, in_len, in_ch, out_ch, kernel, num_classes, mean, std,
    # conv_w (out_ch, in_ch, kernel), conv_b (out_ch), fc_w (C, H), fc_b (C)
    header = struct.pack("<7i2f", MAGIC, d, IN_CH, OUT_CH, KERNEL, NUM_CLASSES, 0, 0, mean, std)
    # Note: two dummy ints to align? Actually we pack 7 ints then 2 floats.
    # Let's compute exact sizes:
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    fc_w_bytes = fc_w.astype("<f4").tobytes()
    fc_b_bytes = fc_b.astype("<f4").tobytes()
    out = header + conv_w_bytes + conv_b_bytes + fc_w_bytes + fc_b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* feat-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index). */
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
    if (nw < 40) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hdr = (int32_t *)wbuf;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int in_len = hdr[1], in_ch = hdr[2], out_ch = hdr[3], kernel = hdr[4], num_classes = hdr[5];
    // hdr[6], hdr[7] are dummy ints
    float *fptr = (float *)(hdr + 8);
    float mean = fptr[0], std = fptr[1];
    float *conv_w = fptr + 2;
    float *conv_b = conv_w + out_ch * in_ch * kernel;
    float *fc_w = conv_b + out_ch;
    float *fc_b = fc_w + num_classes * out_ch;

    // Validate sizes
    long expected = 40 + (2 + out_ch * in_ch * kernel + out_ch + num_classes * out_ch + num_classes) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(in_len * sizeof(float));
    float *conv_out = malloc(out_ch * in_len * sizeof(float));
    float *pooled = malloc(out_ch * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != in_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, in_len); return 3; }
        // Normalize
        for (int j = 0; j < in_len; j++) input[j] = (xi[j] - mean) / std;
        // Conv1d with padding=1
        for (int c_out = 0; c_out < out_ch; c_out++) {
            for (int t = 0; t < in_len; t++) {
                float sum = conv_b[c_out];
                for (int c_in = 0; c_in < in_ch; c_in++) {
                    for (int kk = 0; kk < kernel; kk++) {
                        int idx = t + kk - 1; // padding=1
                        float val = (idx >= 0 && idx < in_len) ? input[idx] : 0.0f;
                        sum += val * conv_w[(c_out * in_ch + c_in) * kernel + kk];
                    }
                }
                conv_out[c_out * in_len + t] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // Global max pool
        for (int c_out = 0; c_out < out_ch; c_out++) {
            float maxv = -1e30f;
            for (int t = 0; t < in_len; t++) {
                float v = conv_out[c_out * in_len + t];
                if (v > maxv) maxv = v;
            }
            pooled[c_out] = maxv;
        }
        // Linear
        for (int c = 0; c < num_classes; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < out_ch; h++) sum += pooled[h] * fc_w[c * out_ch + h];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```