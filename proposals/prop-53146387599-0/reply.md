```hypothesis
Propose a tiny 1D CNN (anocnn) with 8 filters of kernel size 3, global average pooling, and a linear classifier. This architecture captures local patterns (spikes, frequency changes) and is shift-invariant, suitable for the injected anomalies. It has only ~50 parameters, so inference is extremely fast (few thousand instructions). If dev accuracy is below 0.97, the model is too simple.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
VAL_SPLIT = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 array, map to [-1, 1] assuming 0..255
    return (x.astype(np.float32) - 127.5) / 127.5

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # split: last 20% validation
    val_size = int(n * VAL_SPLIT)
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    X_train = normalize(X_train)
    X_val = normalize(X_val)

    # Model parameters
    # conv: 8 filters, 1 in channel, kernel 3 -> weight (8,1,3), bias (8)
    # fc: 8 -> 2 -> weight (8,2), bias (2)
    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / 3), (8, 1, 3)).astype(np.float32)
    conv_b = np.zeros(8, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / 8), (8, 2)).astype(np.float32)
    fc_b = np.zeros(2, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X, training=True):
        # X: (N, 64)
        N = X.shape[0]
        # conv1d with padding=1
        # output: (N, 8, 64)
        conv_out = np.zeros((N, 8, 64), np.float32)
        for c in range(8):
            w = conv_w[c, 0]  # (3,)
            b = conv_b[c]
            # vectorized convolution
            # pad X with zeros on both sides
            X_pad = np.pad(X, ((0,0),(1,1)), mode='constant', constant_values=0)  # (N, 66)
            # compute for each position
            conv_out[:, c, :] = (b +
                                 X_pad[:, 0:64] * w[0] +
                                 X_pad[:, 1:65] * w[1] +
                                 X_pad[:, 2:66] * w[2])
        relu_out = np.maximum(conv_out, 0)
        # global average pooling
        gap = relu_out.mean(axis=2)  # (N, 8)
        logits = gap @ fc_w + fc_b   # (N, 2)
        return logits, relu_out, gap

    def loss_grad(logits, y):
        # logits (N,2), y (N,)
        N = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        loss = -np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1) / np.exp(logits - logits.max(axis=1, keepdims=True))[np.arange(N), y]).mean()
        return loss, probs.astype(np.float32)

    def backward(grad_logits, relu_out, gap, X):
        # grad_logits: (N,2)
        N = X.shape[0]
        # fc gradients
        grad_fc_w = gap.T @ grad_logits  # (8,2)
        grad_fc_b = grad_logits.sum(axis=0)  # (2,)
        grad_gap = grad_logits @ fc_w.T  # (N,8)

        # ReLU gradient
        grad_relu = grad_gap[:, :, np.newaxis] / 64.0  # (N,8,1) -> broadcast to (N,8,64)
        grad_relu = grad_relu * (relu_out > 0)

        # conv gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        X_pad = np.pad(X, ((0,0),(1,1)), mode='constant', constant_values=0)  # (N,66)
        for c in range(8):
            g = grad_relu[:, c, :]  # (N,64)
            grad_conv_b[c] = g.sum()
            # w[0] * X_pad[:,0:64], w[1] * X_pad[:,1:65], w[2] * X_pad[:,2:66]
            grad_conv_w[c, 0, 0] = (g * X_pad[:, 0:64]).sum()
            grad_conv_w[c, 0, 1] = (g * X_pad[:, 1:65]).sum()
            grad_conv_w[c, 0, 2] = (g * X_pad[:, 2:66]).sum()
        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    best_val_acc = 0
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        # shuffle training data
        idx = rng.permutation(train_size)
        X_shuf = X_train[idx]
        y_shuf = y_train[idx]

        for s in range(0, train_size, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            logits, relu_out, gap = forward(xb)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(grad_logits, relu_out, gap, xb)
            # add L2
            for i, p in enumerate(params):
                grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _, _ = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch > 20:
            break

    print(f"Best val acc: {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # Retrain on full dataset for best_epoch+1 epochs
    params = [p.copy() for p in best_params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    X_full = normalize(X_bytes)
    for epoch in range(best_epoch + 1):
        idx = rng.permutation(n)
        X_shuf = X_full[idx]
        y_shuf = y[idx]
        for s in range(0, n, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            logits, relu_out, gap = forward(xb)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(grad_logits, relu_out, gap, xb)
            for i, p in enumerate(params):
                grads[i] += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    conv_w, conv_b, fc_w, fc_b = params
    # flatten in order: conv_w (8,1,3) -> 24, conv_b 8, fc_w (8,2) -> 16, fc_b 2
    magic = 0x414E4F43  # 'ANOC'
    version = 1
    header = struct.pack("<7I", magic, version, d, 1, 8, 3, C)
    weight_bytes = (conv_w.astype("<f4").tobytes() +
                    conv_b.astype("<f4").tobytes() +
                    fc_w.astype("<f4").tobytes() +
                    fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + weight_bytes)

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
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F43) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t version = hd[1];
    uint32_t d = hd[2];
    uint32_t in_ch = hd[3];
    uint32_t out_ch = hd[4];
    uint32_t kernel = hd[5];
    uint32_t C = hd[6];
    if (d != 64 || in_ch != 1 || out_ch != 8 || kernel != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected_floats = 8*1*3 + 8 + 8*2 + 2; // 50
    if (nw != 28 + expected_floats * 4) {
        fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, 28 + expected_floats*4);
        return 3;
    }
    float *weights = (float *)(wb + 28);
    float *conv_w = weights;                 // 24
    float *conv_b = weights + 24;            // 8
    float *fc_w = weights + 24 + 8;          // 16
    float *fc_b = weights + 24 + 8 + 16;     // 2

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input[64];
    float conv_out[8][64];
    float relu_out[8][64];
    float gap[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        // normalize to [-1,1]
        for (int j = 0; j < 64; j++) {
            input[j] = (xi[j] - 127.5f) / 127.5f;
        }
        // conv1d with padding=1 (zero padding)
        for (int c = 0; c < 8; c++) {
            float b = conv_b[c];
            float w0 = conv_w[c*3 + 0];
            float w1 = conv_w[c*3 + 1];
            float w2 = conv_w[c*3 + 2];
            // t=0: pad left = 0
            conv_out[c][0] = b + input[0]*w1 + input[1]*w2;
            // t=1..62
            for (int t = 1; t < 63; t++) {
                conv_out[c][t] = b + input[t-1]*w0 + input[t]*w1 + input[t+1]*w2;
            }
            // t=63: pad right = 0
            conv_out[c][63] = b + input[62]*w0 + input[63]*w1;
            // ReLU
            for (int t = 0; t < 64; t++) {
                relu_out[c][t] = conv_out[c][t] > 0 ? conv_out[c][t] : 0.0f;
            }
        }
        // global average pooling
        for (int c = 0; c < 8; c++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += relu_out[c][t];
            gap[c] = sum / 64.0f;
        }
        // linear
        for (int cl = 0; cl < 2; cl++) {
            float sum = fc_b[cl];
            for (int c = 0; c < 8; c++) {
                sum += gap[c] * fc_w[c*2 + cl];
            }
            logits[cl] = sum;
        }
        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```