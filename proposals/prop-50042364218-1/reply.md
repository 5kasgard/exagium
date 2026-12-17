```hypothesis
Family: label-cnn1d (1D convolutional network for time-series anomaly detection).
Reason: The task involves 64-sample temporal windows where anomalies are local patterns (spikes, level shifts, frequency changes). A small 1D CNN with two convolutional layers can capture local temporal features better than a per-sample linear model, while remaining extremely lightweight (≈600 parameters). Global average pooling reduces temporal dimension without extra parameters. Expected to beat label-linear on accuracy due to translation-invariant feature learning; if dev accuracy does not improve by ≥0.5% over label-linear, the family is not justified.
```

```python
"""1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single-threaded, numpy only.
Architecture: Input(1,64) -> Conv1d(8,k=5,pad=2) -> ReLU -> Conv1d(16,k=3,pad=1) -> ReLU -> GlobalAvgPool -> Linear(16,2).
Adam lr=1e-3, L2=1e-4, batch=64, max_epochs=100. Tuning on last 20% of train.in."""
import json, math, struct, sys
import numpy as np

SEED = 42
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_SPLIT = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size, padding):
    """x: (N, C, L) -> (N, C*kernel_size, L_out)"""
    N, C, L = x.shape
    L_out = L + 2*padding - kernel_size + 1
    x_pad = np.pad(x, ((0,0),(0,0),(padding,padding)), mode='constant')
    cols = np.lib.stride_tricks.as_strided(
        x_pad, shape=(N, C, kernel_size, L_out),
        strides=(x_pad.strides[0], x_pad.strides[1], x_pad.strides[2], x_pad.strides[2]),
        writeable=False
    )
    return cols.reshape(N, C*kernel_size, L_out)

def col2im(cols, x_shape, kernel_size, padding):
    N, C, L = x_shape
    L_out = cols.shape[2]
    x_pad = np.zeros((N, C, L + 2*padding), dtype=cols.dtype)
    cols_reshaped = cols.reshape(N, C, kernel_size, L_out)
    for k in range(kernel_size):
        x_pad[:, :, k:k+L_out] += cols_reshaped[:, :, k, :]
    if padding:
        return x_pad[:, :, padding:-padding]
    return x_pad

class Conv1d:
    def __init__(self, in_ch, out_ch, k, padding, rng):
        self.in_ch, self.out_ch, self.k, self.pad = in_ch, out_ch, k, padding
        scale = math.sqrt(2.0 / (in_ch * k))
        self.W = rng.normal(0, scale, (out_ch, in_ch * k)).astype(np.float32)
        self.b = np.zeros(out_ch, np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.cache = None
    def forward(self, x):
        """x: (N, C_in, L_in) -> (N, C_out, L_out)"""
        N, C_in, L_in = x.shape
        L_out = L_in + 2*self.pad - self.k + 1
        cols = im2col(x, self.k, self.pad)  # (N, C_in*k, L_out)
        # W: (C_out, C_in*k) -> out: (N, C_out, L_out)
        out = np.matmul(self.W, cols) + self.b[:, None]
        self.cache = (x, cols)
        return out
    def backward(self, grad_out):
        x, cols = self.cache
        N = x.shape[0]
        # grad_W = grad_out @ cols^T / N? Actually sum over N and L_out
        self.dW = np.matmul(grad_out, cols.transpose(0,2,1)).sum(axis=0) / N
        self.db = grad_out.sum(axis=(0,2)) / N
        # grad_cols = W^T @ grad_out
        grad_cols = np.matmul(self.W.T, grad_out)  # (N, C_in*k, L_out)
        grad_x = col2im(grad_cols, x.shape, self.k, self.pad)
        return grad_x

class ReLU:
    def __init__(self): self.cache = None
    def forward(self, x):
        self.cache = x
        return np.maximum(x, 0)
    def backward(self, grad_out):
        x = self.cache
        return grad_out * (x > 0)

class GlobalAvgPool:
    def __init__(self): self.cache = None
    def forward(self, x):
        self.cache = x.shape
        return x.mean(axis=2)  # (N, C)
    def backward(self, grad_out):
        N, C = grad_out.shape
        _, _, L = self.cache
        return grad_out[:, :, None].repeat(L, axis=2) / L

class Linear:
    def __init__(self, in_f, out_f, rng):
        self.in_f, self.out_f = in_f, out_f
        scale = math.sqrt(2.0 / in_f)
        self.W = rng.normal(0, scale, (out_f, in_f)).astype(np.float32)
        self.b = np.zeros(out_f, np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.cache = None
    def forward(self, x):
        self.cache = x
        return x @ self.W.T + self.b
    def backward(self, grad_out):
        x = self.cache
        self.dW = grad_out.T @ x / x.shape[0]
        self.db = grad_out.mean(axis=0)
        return grad_out @ self.W

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1
    grad /= len(y)
    return loss, grad

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, d = X.shape
    assert d == 64

    # Split train/val (last 20% for validation)
    val_size = int(N * VAL_SPLIT)
    train_size = N - val_size
    idx = np.arange(N)
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    # Normalization per time step (on train split)
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_n = normalize(X_train)[:, None, :]  # (N, 1, 64)
    X_val_n = normalize(X_val)[:, None, :]

    rng = np.random.default_rng(SEED)

    # Build model
    conv1 = Conv1d(1, 8, 5, 2, rng)
    relu1 = ReLU()
    conv2 = Conv1d(8, 16, 3, 1, rng)
    relu2 = ReLU()
    pool = GlobalAvgPool()
    linear = Linear(16, 2, rng)

    params = [conv1.W, conv1.b, conv2.W, conv2.b, linear.W, linear.b]
    grads = [conv1.dW, conv1.db, conv2.dW, conv2.db, linear.dW, linear.db]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle
        perm = rng.permutation(train_size)
        X_shuf, y_shuf = X_train_n[perm], y_train[perm]
        for s in range(0, train_size, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            # Forward
            x = conv1.forward(xb)
            x = relu1.forward(x)
            x = conv2.forward(x)
            x = relu2.forward(x)
            x = pool.forward(x)
            logits = linear.forward(x)
            loss, grad = softmax_cross_entropy(logits, yb)
            # Backward
            grad = linear.backward(grad)
            grad = pool.backward(grad)
            grad = relu2.backward(grad)
            grad = conv2.backward(grad)
            grad = relu1.backward(grad)
            conv1.backward(grad)
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p
            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Validation
        x = conv1.forward(X_val_n)
        x = relu1.forward(x)
        x = conv2.forward(x)
        x = relu2.forward(x)
        x = pool.forward(x)
        logits = linear.forward(x)
        val_acc = accuracy(logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stopping if no improvement for 10 epochs? Not required but safe.
    print(f"Best val acc: {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    X_full_n = normalize(X)[:, None, :]
    # Re-initialize model with same seed
    rng = np.random.default_rng(SEED)
    conv1 = Conv1d(1, 8, 5, 2, rng)
    relu1 = ReLU()
    conv2 = Conv1d(8, 16, 3, 1, rng)
    relu2 = ReLU()
    pool = GlobalAvgPool()
    linear = Linear(16, 2, rng)
    params = [conv1.W, conv1.b, conv2.W, conv2.b, linear.W, linear.b]
    grads = [conv1.dW, conv1.db, conv2.dW, conv2.db, linear.dW, linear.db]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(N)
        X_shuf, y_shuf = X_full_n[perm], y[perm]
        for s in range(0, N, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            x = conv1.forward(xb)
            x = relu1.forward(x)
            x = conv2.forward(x)
            x = relu2.forward(x)
            x = pool.forward(x)
            logits = linear.forward(x)
            loss, grad = softmax_cross_entropy(logits, yb)
            grad = linear.backward(grad)
            grad = pool.backward(grad)
            grad = relu2.backward(grad)
            grad = conv2.backward(grad)
            grad = relu1.backward(grad)
            conv1.backward(grad)
            for i, p in enumerate(params):
                grads[i] += L2 * p
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    # Format: magic, d, num_conv_layers, then per conv layer: in_ch, out_ch, k, pad
    # then dense_in, dense_out
    # then mean[d], std[d]
    # then conv1 W (out_ch, in_ch*k), conv1 b, conv2 W, conv2 b
    # then dense W, dense b
    magic = 0x434E4E31  # 'CNN1'
    num_conv = 2
    conv1_in, conv1_out, conv1_k, conv1_pad = 1, 8, 5, 2
    conv2_in, conv2_out, conv2_k, conv2_pad = 8, 16, 3, 1
    dense_in, dense_out = 16, 2

    # Pack
    header = struct.pack("<iiiiiiiiiii",
        magic, d, num_conv,
        conv1_in, conv1_out, conv1_k, conv1_pad,
        conv2_in, conv2_out, conv2_k, conv2_pad,
        dense_in, dense_out)
    # But header is variable; better to pack step by step
    out = bytearray()
    out += struct.pack("<i", magic)
    out += struct.pack("<i", d)
    out += struct.pack("<i", num_conv)
    out += struct.pack("<iiii", conv1_in, conv1_out, conv1_k, conv1_pad)
    out += struct.pack("<iiii", conv2_in, conv2_out, conv2_k, conv2_pad)
    out += struct.pack("<ii", dense_in, dense_out)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv1.W.astype("<f4").tobytes()
    out += conv1.b.astype("<f4").tobytes()
    out += conv2.W.astype("<f4").tobytes()
    out += conv2.b.astype("<f4").tobytes()
    out += linear.W.astype("<f4").tobytes()
    out += linear.b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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

/* 1D convolution with padding=same, stride=1.
 * in: (C_in, L_in), weight: (C_out, C_in, K), bias: (C_out)
 * out: (C_out, L_in) */
static void conv1d(const float *in, int C_in, int L_in,
                   const float *weight, const float *bias,
                   int C_out, int K, int pad,
                   float *out) {
    int L_out = L_in;  // same padding
    for (int oc = 0; oc < C_out; oc++) {
        for (int t = 0; t < L_out; t++) {
            float sum = bias[oc];
            for (int ic = 0; ic < C_in; ic++) {
                for (int k = 0; k < K; k++) {
                    int idx = t + k - pad;
                    if (idx >= 0 && idx < L_in) {
                        sum += in[ic * L_in + idx] * weight[(oc * C_in + ic) * K + k];
                    }
                }
            }
            out[oc * L_out + t] = sum;
        }
    }
}

static void relu(float *x, int n) {
    for (int i = 0; i < n; i++) if (x[i] < 0) x[i] = 0;
}

static void global_avg_pool(const float *in, int C, int L, float *out) {
    for (int c = 0; c < C; c++) {
        float sum = 0;
        for (int t = 0; t < L; t++) sum += in[c * L + t];
        out[c] = sum / L;
    }
}

static void linear(const float *in, int in_f, const float *W, const float *b, int out_f, float *out) {
    for (int o = 0; o < out_f; o++) {
        float sum = b[o];
        for (int i = 0; i < in_f; i++) sum += in[i] * W[o * in_f + i];
        out[o] = sum;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const unsigned char *p = wb;
    #define READ_INT(dst) do { if (p + 4 > wb + nw) {fprintf(stderr,"truncated weights\n");return 3;} dst = p[0]|p[1]<<8|p[2]<<16|p[3]<<24; p+=4; } while(0)
    #define READ_FLOAT(dst) do { if (p + 4 > wb + nw) {fprintf(stderr,"truncated weights\n");return 3;} uint32_t u = p[0]|p[1]<<8|p[2]<<16|p[3]<<24; dst = *(float*)&u; p+=4; } while(0)

    int32_t magic; READ_INT(magic);
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d; READ_INT(d);
    if (d != 64) { fprintf(stderr, "unexpected input length %d\n", d); return 3; }
    int num_conv; READ_INT(num_conv);
    if (num_conv != 2) { fprintf(stderr, "unexpected num_conv %d\n", num_conv); return 3; }

    int conv1_in, conv1_out, conv1_k, conv1_pad;
    READ_INT(conv1_in); READ_INT(conv1_out); READ_INT(conv1_k); READ_INT(conv1_pad);
    int conv2_in, conv2_out, conv2_k, conv2_pad;
    READ_INT(conv2_in); READ_INT(conv2_out); READ_INT(conv2_k); READ_INT(conv2_pad);
    int dense_in, dense_out;
    READ_INT(dense_in); READ_INT(dense_out);

    if (conv1_in!=1 || conv1_out!=8 || conv1_k!=5 || conv1_pad!=2 ||
        conv2_in!=8 || conv2_out!=16 || conv2_k!=3 || conv2_pad!=1 ||
        dense_in!=16 || dense_out!=2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }

    float mean[64], std[64];
    for (int i=0;i<64;i++) READ_FLOAT(mean[i]);
    for (int i=0;i<64;i++) READ_FLOAT(std[i]);

    float *conv1_W = malloc(conv1_out * conv1_in * conv1_k * sizeof(float));
    float *conv1_b = malloc(conv1_out * sizeof(float));
    float *conv2_W = malloc(conv2_out * conv2_in * conv2_k * sizeof(float));
    float *conv2_b = malloc(conv2_out * sizeof(float));
    float *dense_W = malloc(dense_out * dense_in * sizeof(float));
    float *dense_b = malloc(dense_out * sizeof(float));

    for (int i=0;i<conv1_out*conv1_in*conv1_k;i++) READ_FLOAT(conv1_W[i]);
    for (int i=0;i<conv1_out;i++) READ_FLOAT(conv1_b[i]);
    for (int i=0;i<conv2_out*conv2_in*conv2_k;i++) READ_FLOAT(conv2_W[i]);
    for (int i=0;i<conv2_out;i++) READ_FLOAT(conv2_b[i]);
    for (int i=0;i<dense_out*dense_in;i++) READ_FLOAT(dense_W[i]);
    for (int i=0;i<dense_out;i++) READ_FLOAT(dense_b[i]);

    // Buffers
    float in_norm[64];
    float conv1_out_buf[8 * 64];
    float conv2_out_buf[16 * 64];
    float pool_out[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Conv1
        conv1d(in_norm, 1, 64, conv1_W, conv1_b, 8, 5, 2, conv1_out_buf);
        relu(conv1_out_buf, 8*64);
        // Conv2
        conv1d(conv1_out_buf, 8, 64, conv2_W, conv2_b, 16, 3, 1, conv2_out_buf);
        relu(conv2_out_buf, 16*64);
        // GlobalAvgPool
        global_avg_pool(conv2_out_buf, 16, 64, pool_out);
        // Linear
        linear(pool_out, 16, dense_W, dense_b, 2, logits);
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv1_W); free(conv1_b);
    free(conv2_W); free(conv2_b);
    free(dense_W); free(dense_b);
    free(wb); free(x);
    return 0;
}
```