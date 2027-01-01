```hypothesis
Family: label-cnn1d (1D convolutional net with global max-pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture; a small CNN with shared kernels detects them translation-invariantly.  
Failure sign: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with global max-pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters after tuning on the last 20% of train.in
SEED = 1
BATCH = 64
EPOCHS = 30
LR = 3e-3
L2 = 1e-4
# Architecture
IN_CHANNELS = 1
KERNEL_SIZE = 3
OUT_CHANNELS = 16
PADDING = KERNEL_SIZE // 2  # 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class CNN:
    def __init__(self, in_len, classes, seed):
        rng = np.random.default_rng(seed)
        self.in_len = in_len
        self.classes = classes
        # He initialization for ReLU
        fan_in = IN_CHANNELS * KERNEL_SIZE
        self.W_conv = rng.normal(0, math.sqrt(2.0 / fan_in), (OUT_CHANNELS, IN_CHANNELS, KERNEL_SIZE)).astype(np.float32)
        self.b_conv = np.zeros(OUT_CHANNELS, np.float32)
        fan_in_fc = OUT_CHANNELS
        self.W_fc = rng.normal(0, math.sqrt(2.0 / fan_in_fc), (OUT_CHANNELS, classes)).astype(np.float32)
        self.b_fc = np.zeros(classes, np.float32)
        # Adam state
        self.m_W_conv = np.zeros_like(self.W_conv)
        self.v_W_conv = np.zeros_like(self.W_conv)
        self.m_b_conv = np.zeros_like(self.b_conv)
        self.v_b_conv = np.zeros_like(self.b_conv)
        self.m_W_fc = np.zeros_like(self.W_fc)
        self.v_W_fc = np.zeros_like(self.W_fc)
        self.m_b_fc = np.zeros_like(self.b_fc)
        self.v_b_fc = np.zeros_like(self.b_fc)
        self.t = 0

    def forward(self, X):  # X: (batch, in_len, IN_CHANNELS)
        batch = X.shape[0]
        # Pad
        X_pad = np.pad(X, ((0, 0), (PADDING, PADDING), (0, 0)), mode='constant')
        conv_out = np.zeros((batch, self.in_len, OUT_CHANNELS), dtype=np.float32)
        for c in range(OUT_CHANNELS):
            for i in range(self.in_len):
                conv_out[:, i, c] = np.sum(X_pad[:, i:i + KERNEL_SIZE, 0] * self.W_conv[c, 0, :], axis=1)
        conv_out += self.b_conv
        relu_out = np.maximum(conv_out, 0)
        pool_out = np.max(relu_out, axis=1)  # (batch, OUT_CHANNELS)
        logits = pool_out @ self.W_fc + self.b_fc
        return logits, pool_out, relu_out, conv_out, X_pad

    def backward(self, X, y, logits, pool_out, relu_out, conv_out, X_pad, lr):
        batch = X.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y] -= 1.0
        probs /= batch

        # Linear layer
        dW_fc = pool_out.T @ probs + L2 * self.W_fc
        db_fc = probs.sum(axis=0)
        dpool = probs @ self.W_fc.T  # (batch, OUT_CHANNELS)

        # Max-pooling gradient
        max_idx = np.argmax(relu_out, axis=1)  # (batch, OUT_CHANNELS)
        drelu = np.zeros_like(relu_out)
        for b in range(batch):
            for c in range(OUT_CHANNELS):
                drelu[b, max_idx[b, c], c] = dpool[b, c]

        # ReLU gradient
        dconv = drelu * (conv_out > 0)

        # Convolution gradients
        dW_conv = np.zeros_like(self.W_conv)
        db_conv = dconv.sum(axis=(0, 1)) + L2 * self.b_conv
        out_len = self.in_len
        for c in range(OUT_CHANNELS):
            for k in range(KERNEL_SIZE):
                dW_conv[c, 0, k] = np.sum(dconv[:, :, c] * X_pad[:, k:k + out_len, 0]) + L2 * self.W_conv[c, 0, k]

        # Adam update
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        def adam(param, grad, m, v):
            m *= beta1; m += (1 - beta1) * grad
            v *= beta2; v += (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)
            return m, v

        self.m_W_conv, self.v_W_conv = adam(self.W_conv, dW_conv, self.m_W_conv, self.v_W_conv)
        self.m_b_conv, self.v_b_conv = adam(self.b_conv, db_conv, self.m_b_conv, self.v_b_conv)
        self.m_W_fc, self.v_W_fc = adam(self.W_fc, dW_fc, self.m_W_fc, self.v_W_fc)
        self.m_b_fc, self.v_b_fc = adam(self.b_fc, db_fc, self.m_b_fc, self.v_b_fc)

    def predict(self, X):
        logits, _, _, _, _ = self.forward(X)
        return np.argmax(logits, axis=1)

    def save(self, path):
        # Magic 0x434E4E31 ('CNN1'), in_len, IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, classes
        header = struct.pack("<6i", 0x434E4E31, self.in_len, IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, self.classes)
        with open(path, "wb") as f:
            f.write(header)
            f.write(self.W_conv.astype("<f4").tobytes())
            f.write(self.b_conv.astype("<f4").tobytes())
            f.write(self.W_fc.astype("<f4").tobytes())
            f.write(self.b_fc.astype("<f4").tobytes())


def evaluate(model, X, y):
    pred = model.predict(X)
    return (pred == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, seed):
    n, in_len, _ = X_tr.shape
    model = CNN(in_len, 2, seed)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            model.backward(X_tr[idx], y_tr[idx], *model.forward(X_tr[idx]), LR)
    return model


def main():
    card = json.load(open(sys.argv[1]))
    in_bytes = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, in_bytes)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Normalize to [-1, 1]
    X = (X.astype(np.float32) - 127.5) / 127.5
    X = X[:, :, None]  # (n, 64, 1)

    # Split: last 20% for validation (tuning split)
    val_start = int(n * 0.8)
    X_tr, X_val = X[:val_start], X[val_start:]
    y_tr, y_val = y[:val_start], y[val_start:]

    # Hyperparameter grid (fixed after offline tuning)
    best_acc, best_seed = -1, SEED
    for seed in [1, 2, 3]:  # simple seed search for initialization variance
        model = train_model(X_tr, y_tr, X_val, y_val, seed)
        acc = evaluate(model, X_val, y_val)
        if acc > best_acc:
            best_acc, best_seed = acc, seed

    # Retrain on full data with best seed
    final_model = train_model(X, y, X_val, y_val, best_seed)
    final_model.save(sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int in_len = hd[1], in_ch = hd[2], out_ch = hd[3], ksize = hd[4], classes = hd[5];
    if (in_len != 64 || in_ch != 1 || classes != 2 || ksize != 3) {
        fprintf(stderr, "unsupported architecture\n"); return 3;
    }
    long expected = 24 + 4L * (out_ch * ksize + out_ch + out_ch * classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 6);
    const float *b_conv = W_conv + out_ch * ksize;
    const float *W_fc = b_conv + out_ch;
    const float *b_fc = W_fc + out_ch * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(out_ch * in_len * sizeof(float));
    float *pool_out = malloc(out_ch * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != in_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, in_len); return 3; }

        // Normalize input to [-1,1]
        float in[64];
        for (int j = 0; j < in_len; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution with padding=1
        for (int c = 0; c < out_ch; c++) {
            float maxv = -1e30f;
            for (int t = 0; t < in_len; t++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < ksize; kk++) {
                    int idx = t + kk - 1; // padding=1
                    if (idx >= 0 && idx < in_len) sum += in[idx] * W_conv[(c * ksize + kk)];
                }
                if (sum < 0) sum = 0; // ReLU
                conv_out[c * in_len + t] = sum;
                if (sum > maxv) maxv = sum;
            }
            pool_out[c] = maxv;
        }

        // Fully connected
        float scores[2] = {b_fc[0], b_fc[1]};
        for (int c = 0; c < out_ch; c++) {
            scores[0] += pool_out[c] * W_fc[c * classes + 0];
            scores[1] += pool_out[c] * W_fc[c * classes + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```