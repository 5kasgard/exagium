```hypothesis
Family: label-cnn1d – a tiny 1D CNN with one convolutional layer (8 filters, kernel 3, padding 1), global average pooling, and a linear classifier.  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions capture with weight sharing, while the linear baseline uses per-position embeddings that cannot generalize across shifts. The model has only ~66 parameters, so inference is extremely fast (≈1.5k multiply-adds per item).  
Failure signal: If dev accuracy does not exceed label-linear, the anomalies are either not local or the linear per-position embeddings already saturate the task.
```

```python
import json, math, struct, sys
import numpy as np

CONV_CHANNELS = 8
KERNEL_SIZE = 3
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SEED = 1
VAL_SPLIT = 0.2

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
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    val_size = int(n * VAL_SPLIT)
    train_size = n - val_size
    X_train = X_bytes[:train_size]
    y_train = y[:train_size]
    X_val = X_bytes[train_size:]
    y_val = y[train_size:]

    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_norm = normalize(X_train)
    X_val_norm = normalize(X_val)

    rng = np.random.default_rng(SEED)
    conv_w = (rng.normal(0, math.sqrt(2.0 / 3), (CONV_CHANNELS, 1, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(CONV_CHANNELS, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / CONV_CHANNELS), (CONV_CHANNELS, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        B = X_batch.shape[0]
        X_pad = np.pad(X_batch, ((0,0),(1,1)), mode='constant')
        windows = np.lib.stride_tricks.sliding_window_view(X_pad, window_shape=KERNEL_SIZE, axis=1)
        conv_out = np.tensordot(windows, conv_w[:,0,:], axes=([2],[1])) + conv_b
        relu_out = np.maximum(conv_out, 0)
        pool = relu_out.mean(axis=1)
        logits = pool @ fc_w + fc_b
        return logits, pool, relu_out, windows

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        B = logits.shape[0]
        log_probs = np.log(probs[np.arange(B), y_batch] + 1e-12)
        loss = -log_probs.mean()
        grad = probs.copy()
        grad[np.arange(B), y_batch] -= 1.0
        grad /= B
        return loss, grad, probs

    def backward(grad_logits, pool, relu_out, windows, X_batch):
        grad_fc_w = pool.T @ grad_logits
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ fc_w.T
        grad_relu = grad_pool[:, None, :] / 64.0
        grad_relu[relu_out <= 0] = 0
        grad_conv = grad_relu
        grad_conv_b = grad_conv.sum(axis=(0,1))
        grad_conv_w = np.tensordot(windows, grad_conv, axes=([0,1],[0,1])).T
        return grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b

    best_val_acc = 0
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        perm = rng.permutation(train_size)
        X_shuffled = X_train_norm[perm]
        y_shuffled = y_train[perm]
        epoch_loss = 0.0
        num_batches = 0
        for s in range(0, train_size, BATCH):
            idx = slice(s, s+BATCH)
            X_batch = X_shuffled[idx]
            y_batch = y_shuffled[idx]
            logits, pool, relu_out, windows = forward(X_batch)
            loss, grad_logits, _ = softmax_cross_entropy(logits, y_batch)
            epoch_loss += loss
            num_batches += 1
            grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b = backward(grad_logits, pool, relu_out, windows, X_batch)
            grad_conv_w += L2 * conv_w[:,0,:]
            grad_fc_w += L2 * fc_w
            t += 1
            grads = [grad_conv_w[:,None,:], grad_conv_b, grad_fc_w, grad_fc_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        val_logits, _, _, _ = forward(X_val_norm)
        val_preds = val_logits.argmax(axis=1)
        val_acc = (val_preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on full data for best_epoch+1 epochs
    rng = np.random.default_rng(SEED)
    conv_w = (rng.normal(0, math.sqrt(2.0 / 3), (CONV_CHANNELS, 1, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(CONV_CHANNELS, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / CONV_CHANNELS), (CONV_CHANNELS, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    X_all_norm = normalize(X_bytes)
    for epoch in range(best_epoch + 1):
        perm = rng.permutation(n)
        X_shuffled = X_all_norm[perm]
        y_shuffled = y[perm]
        for s in range(0, n, BATCH):
            idx = slice(s, s+BATCH)
            X_batch = X_shuffled[idx]
            y_batch = y_shuffled[idx]
            logits, pool, relu_out, windows = forward(X_batch)
            loss, grad_logits, _ = softmax_cross_entropy(logits, y_batch)
            grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b = backward(grad_logits, pool, relu_out, windows, X_batch)
            grad_conv_w += L2 * conv_w[:,0,:]
            grad_fc_w += L2 * fc_w
            t += 1
            grads = [grad_conv_w[:,None,:], grad_conv_b, grad_fc_w, grad_fc_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    conv_w, conv_b, fc_w, fc_b = params

    magic = 0x434E4E31
    header = struct.pack("<7i", magic, d, 1, CONV_CHANNELS, KERNEL_SIZE, C, best_epoch)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(mean.astype("<f4").tobytes())
        f.write(std.astype("<f4").tobytes())
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(fc_w.astype("<f4").tobytes())
        f.write(fc_b.astype("<f4").tobytes())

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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int input_len = hd[1];
    int in_channels = hd[2];
    int out_channels = hd[3];
    int kernel_size = hd[4];
    int num_classes = hd[5];
    if (input_len != 64 || in_channels != 1 || out_channels != 8 || kernel_size != 3 || num_classes != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 28 + (long)input_len * 2 * 4 + (long)out_channels * in_channels * kernel_size * 4 + (long)out_channels * 4 + (long)out_channels * num_classes * 4 + (long)num_classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 7);
    float *std = mean + input_len;
    float *conv_w = std + input_len;
    float *conv_b = conv_w + (long)out_channels * in_channels * kernel_size;
    float *fc_w = conv_b + out_channels;
    float *fc_b = fc_w + (long)out_channels * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool_sum = malloc(sizeof(float) * out_channels);
    float *scores = malloc(sizeof(float) * num_classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != input_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, input_len); return 3; }

        for (int c = 0; c < out_channels; c++) pool_sum[c] = 0.0f;

        for (int t = 0; t < input_len; t++) {
            float x_norm = (xi[t] - mean[t]) / std[t];
            for (int c = 0; c < out_channels; c++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t - 1 + kk;
                    if (idx >= 0 && idx < input_len) {
                        float w = conv_w[(c * in_channels * kernel_size) + kk];
                        sum += ((xi[idx] - mean[idx]) / std[idx]) * w;
                    }
                }
                if (sum > 0.0f) pool_sum[c] += sum;
            }
        }

        for (int c = 0; c < out_channels; c++) pool_sum[c] /= input_len;

        for (int cl = 0; cl < num_classes; cl++) {
            float sc = fc_b[cl];
            for (int c = 0; c < out_channels; c++) {
                sc += pool_sum[c] * fc_w[c * num_classes + cl];
            }
            scores[cl] = sc;
        }

        unsigned char best = 0;
        for (int cl = 1; cl < num_classes; cl++) if (scores[cl] > scores[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }

    free(pool_sum);
    free(scores);
    if (x) free(x);
    free(hd);
    return 0;
}
```