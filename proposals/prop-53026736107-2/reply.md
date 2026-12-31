```hypothesis
The anomaly task involves detecting injected spikes, level shifts, or frequency changes in 64-sample sinusoids. A linear model on raw bytes cannot easily capture these local temporal patterns. A tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear) extracts shift-invariant features at minimal cost. If dev accuracy does not beat label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 12345
CONV_FILTERS = 8
KERNEL_SIZE = 3
PADDING = 1
STRIDE = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10
VAL_FRACTION = 0.2

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def normalize(x):  # x: uint8 (N, 64) -> float32 (N, 64) in [-1, 1]
    return (x.astype(np.float32) - 127.5) / 127.5

def im2col(x, kernel_size, padding, stride):  # x: (N, L) -> (N, L_out, kernel_size)
    N, L = x.shape
    if padding:
        x = np.pad(x, ((0,0),(padding,padding)), mode='constant')
    L_out = (L + 2*padding - kernel_size) // stride + 1
    cols = np.lib.stride_tricks.sliding_window_view(x, kernel_size, axis=1)[:, ::stride]
    return cols  # (N, L_out, kernel_size)

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad, probs

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, L = X_bytes.shape
    assert L == 64 and C == 2

    rng = np.random.default_rng(SEED)
    X = normalize(X_bytes)

    # Split: last 20% for validation (tuning split)
    val_size = int(N * VAL_FRACTION)
    idx = np.arange(N)
    rng.shuffle(idx)
    train_idx, val_idx = idx[val_size:], idx[:val_size]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Initialize weights
    # Conv: (out_channels, in_channels, kernel_size) -> in_channels=1
    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL_SIZE)), (CONV_FILTERS, 1, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(CONV_FILTERS, np.float32)
    # Linear: (num_classes, CONV_FILTERS)
    W_lin = rng.normal(0, math.sqrt(2.0 / CONV_FILTERS), (C, CONV_FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training data
        perm = rng.permutation(len(X_train))
        X_train, y_train = X_train[perm], y_train[perm]

        for s in range(0, len(X_train), BATCH):
            xb = X_train[s:s+BATCH]
            yb = y_train[s:s+BATCH]
            n_b = len(xb)

            # Forward
            cols = im2col(xb, KERNEL_SIZE, PADDING, STRIDE)  # (n_b, 64, 3)
            conv_out = np.einsum('btk,fck->btf', cols, W_conv) + b_conv  # (n_b, 64, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)  # (n_b, F)
            logits = pool_out @ W_lin.T + b_lin  # (n_b, C)

            loss, dlogits, _ = softmax_cross_entropy(logits, yb)

            # Backward
            # Linear
            dW_lin = dlogits.T @ pool_out + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dpool = dlogits @ W_lin  # (n_b, F)

            # MaxPool + ReLU
            # Find argmax per sample per filter
            argmax_t = relu_out.argmax(axis=1)  # (n_b, F)
            mask = np.zeros_like(relu_out)
            mask[np.arange(n_b)[:,None], argmax_t, np.arange(CONV_FILTERS)] = 1.0
            drelu = dpool[:, None, :] * mask  # (n_b, 64, F)
            dconv = drelu * (conv_out > 0)

            # Conv
            dW_conv = np.einsum('btf,btk->fk', dconv, cols) + L2 * W_conv
            db_conv = dconv.sum(axis=(0,1))

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        cols_val = im2col(X_val, KERNEL_SIZE, PADDING, STRIDE)
        conv_val = np.einsum('btk,fck->btf', cols_val, W_conv) + b_conv
        relu_val = np.maximum(conv_val, 0)
        pool_val = relu_val.max(axis=1)
        logits_val = pool_val @ W_lin.T + b_lin
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # Retrain on full data for best_epoch epochs
    W_conv, b_conv, W_lin, b_lin = best_params
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch):
        perm = rng.permutation(N)
        X_shuf, y_shuf = X[perm], y[perm]
        for s in range(0, N, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            n_b = len(xb)

            cols = im2col(xb, KERNEL_SIZE, PADDING, STRIDE)
            conv_out = np.einsum('btk,fck->btf', cols, W_conv) + b_conv
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)
            logits = pool_out @ W_lin.T + b_lin

            loss, dlogits, _ = softmax_cross_entropy(logits, yb)

            dW_lin = dlogits.T @ pool_out + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dpool = dlogits @ W_lin

            argmax_t = relu_out.argmax(axis=1)
            mask = np.zeros_like(relu_out)
            mask[np.arange(n_b)[:,None], argmax_t, np.arange(CONV_FILTERS)] = 1.0
            drelu = dpool[:, None, :] * mask
            dconv = drelu * (conv_out > 0)

            dW_conv = np.einsum('btf,btk->fk', dconv, cols) + L2 * W_conv
            db_conv = dconv.sum(axis=(0,1))

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    # Format: magic, L, in_ch, out_ch, kernel, padding, stride, then all floats
    magic = 0x434F4E31  # 'CON1'
    header = struct.pack("<7i", magic, L, 1, CONV_FILTERS, KERNEL_SIZE, PADDING, STRIDE)
    # Flatten in order: W_conv (F,1,K), b_conv (F), W_lin (C,F), b_lin (C)
    flat = np.concatenate([
        W_conv.ravel(),
        b_conv.ravel(),
        W_lin.ravel(),
        b_lin.ravel()
    ]).astype(np.float32)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(flat.tobytes())

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = { (unsigned char)(len & 0xFF), (unsigned char)((len>>8)&0xFF),
                             (unsigned char)((len>>16)&0xFF), (unsigned char)((len>>24)&0xFF) };
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, ilen = 0;
    long N = atol(argv[3]);
    unsigned char *wbuf = slurp(argv[1], &wlen);
    unsigned char *ibuf = N ? slurp(argv[2], &ilen) : NULL;

    // Parse header
    if (wlen < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wbuf;
    if (hdr[0] != 0x434F4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hdr[1], in_ch = hdr[2], F = hdr[3], K = hdr[4], pad = hdr[5], stride = hdr[6];
    if (L != 64 || in_ch != 1 || K != 3 || pad != 1 || stride != 1) {
        fprintf(stderr, "unsupported architecture\n"); return 3;
    }
    int C = 2;  // fixed for this task

    // Expected weight size: 7*4 + 4*(F*1*K + F + C*F + C) bytes
    long expected = 28 + 4L * (F * K + F + C * F + C);
    if (wlen != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", wlen, expected); return 3; }

    float *weights = (float *)(wbuf + 28);
    float *W_conv = weights;                          // [F][K]
    float *b_conv = W_conv + F * K;                   // [F]
    float *W_lin = b_conv + F;                        // [C][F]
    float *b_lin = W_lin + C * F;                     // [C]

    // Allocate intermediate buffers
    float *conv_out = malloc(L * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    long ipos = 0;
    for (long n = 0; n < N; n++) {
        uint32_t rec_len;
        const unsigned char *rec = next_rec(ibuf, ilen, &ipos, &rec_len);
        if (rec_len != (uint32_t)L) { fprintf(stderr, "record %ld length %u != %d\n", n, rec_len, L); return 3; }

        // Normalize input to [-1,1]
        float input[64];
        for (int i = 0; i < L; i++) input[i] = (rec[i] - 127.5f) / 127.5f;

        // Convolution with padding=1, stride=1 -> output length L
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L; t++) {
                float sum = b_conv[f];
                for (int k = 0; k < K; k++) {
                    int idx = t + k - 1;  // because padding=1
                    if (idx >= 0 && idx < L) sum += input[idx] * W_conv[f * K + k];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global max pooling over time
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < L; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[c * F + f];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pool_out);
    free(logits);
    free(wbuf);
    if (ibuf) free(ibuf);
    return 0;
}
```