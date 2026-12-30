```hypothesis
Family: label-tconv1d (tiny 1D temporal convolution + global average pooling + linear).
Why: Anomalies (spikes, level shifts, frequency changes) in sinusoids create distinct local temporal patterns that a small convolutional filter can detect better than per-sample linear weights. The model adds only ~200 params (kernel=3, 8 channels) and negligible compute.
Failure: If dev accuracy <= label-linear, or inference cost exceeds 2x label-linear.
```
```python
import json, math, struct, sys

import numpy as np

KERNEL = 3
CHANNELS_OPTIONS = [4, 8, 16]
LR_OPTIONS = [0.01, 0.003]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1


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
    C = card["classes"]
    assert d == 64

    # Tuning split: last 20%
    split = n - n // 5
    X_train, X_val = X_bytes[:split], X_bytes[split:]
    y_train, y_val = y[:split], y[split:]

    # Normalization stats on training split for hyperparameter search
    mean_train = X_train.mean(axis=0).astype(np.float32)
    std_train = X_train.std(axis=0).astype(np.float32)
    std_train[std_train < 1e-8] = 1.0

    def normalize(X, mean, std):
        return (X.astype(np.float32) - mean) / std

    X_train_norm = normalize(X_train, mean_train, std_train)
    X_val_norm = normalize(X_val, mean_train, std_train)

    best_acc = -1.0
    best_C_out = 8
    best_lr = 0.003
    rng = np.random.default_rng(SEED)

    for C_out in CHANNELS_OPTIONS:
        for lr in LR_OPTIONS:
            # Initialize
            W_conv = (rng.uniform(-1, 1, (C_out, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
            b_conv = np.zeros(C_out, np.float32)
            W_fc = (rng.uniform(-1, 1, (C_out, C)) * math.sqrt(6.0 / C_out)).astype(np.float32)
            b_fc = np.zeros(C, np.float32)
            params = [W_conv, b_conv, W_fc, b_fc]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            t = 0

            n_tr = X_train_norm.shape[0]
            max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))

            for _ in range(max_epochs):
                order = rng.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx = order[s:s + BATCH]
                    xb = X_train_norm[idx]
                    yb = y_train[idx]
                    B = xb.shape[0]

                    # Forward
                    conv_out = np.zeros((B, d - KERNEL + 1, C_out), dtype=np.float32)
                    for c in range(C_out):
                        for k in range(KERNEL):
                            conv_out[:, :, c] += xb[:, k:k + d - KERNEL + 1] * W_conv[c, k]
                        conv_out[:, :, c] += b_conv[c]
                    np.maximum(conv_out, 0, out=conv_out)
                    feat = conv_out.mean(axis=1)
                    logits = feat @ W_fc + b_fc

                    # Loss gradient
                    logits_max = logits.max(axis=1, keepdims=True)
                    exp_logits = np.exp(logits - logits_max)
                    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                    grad_logits = probs
                    grad_logits[np.arange(B), yb] -= 1.0
                    grad_logits /= B

                    # Backprop
                    grad_W_fc = feat.T @ grad_logits + L2 * W_fc
                    grad_b_fc = grad_logits.sum(axis=0)
                    grad_feat = grad_logits @ W_fc.T
                    grad_conv_out = grad_feat[:, None, :] / (d - KERNEL + 1)
                    grad_conv_out *= (conv_out > 0)

                    grad_W_conv = np.zeros_like(W_conv)
                    grad_b_conv = np.zeros_like(b_conv)
                    for c in range(C_out):
                        for k in range(KERNEL):
                            grad_W_conv[c, k] = np.sum(xb[:, k:k + d - KERNEL + 1] * grad_conv_out[:, :, c]) + L2 * W_conv[c, k]
                        grad_b_conv[c] = np.sum(grad_conv_out[:, :, c])

                    grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr
                        v *= 0.999; v += 0.001 * gr * gr
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Validate
            B = X_val_norm.shape[0]
            conv_out = np.zeros((B, d - KERNEL + 1, C_out), dtype=np.float32)
            for c in range(C_out):
                for k in range(KERNEL):
                    conv_out[:, :, c] += X_val_norm[:, k:k + d - KERNEL + 1] * W_conv[c, k]
                conv_out[:, :, c] += b_conv[c]
            np.maximum(conv_out, 0, out=conv_out)
            feat = conv_out.mean(axis=1)
            logits = feat @ W_fc + b_fc
            preds = logits.argmax(axis=1)
            acc = (preds == y_val).mean()

            if acc > best_acc:
                best_acc = acc
                best_C_out = C_out
                best_lr = lr

    # Retrain on all data with best hyperparameters
    mean_all = X_bytes.mean(axis=0).astype(np.float32)
    std_all = X_bytes.std(axis=0).astype(np.float32)
    std_all[std_all < 1e-8] = 1.0
    X_all_norm = normalize(X_bytes, mean_all, std_all)

    C_out = best_C_out
    lr = best_lr
    rng = np.random.default_rng(SEED)
    W_conv = (rng.uniform(-1, 1, (C_out, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(C_out, np.float32)
    W_fc = (rng.uniform(-1, 1, (C_out, C)) * math.sqrt(6.0 / C_out)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_all_norm[idx]
            yb = y[idx]
            B = xb.shape[0]

            conv_out = np.zeros((B, d - KERNEL + 1, C_out), dtype=np.float32)
            for c in range(C_out):
                for k in range(KERNEL):
                    conv_out[:, :, c] += xb[:, k:k + d - KERNEL + 1] * W_conv[c, k]
                conv_out[:, :, c] += b_conv[c]
            np.maximum(conv_out, 0, out=conv_out)
            feat = conv_out.mean(axis=1)
            logits = feat @ W_fc + b_fc

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            grad_W_fc = feat.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ W_fc.T
            grad_conv_out = grad_feat[:, None, :] / (d - KERNEL + 1)
            grad_conv_out *= (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for c in range(C_out):
                for k in range(KERNEL):
                    grad_W_conv[c, k] = np.sum(xb[:, k:k + d - KERNEL + 1] * grad_conv_out[:, :, c]) + L2 * W_conv[c, k]
                grad_b_conv[c] = np.sum(grad_conv_out[:, :, c])

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, kernel, C_out, C; then mean[d], std[d], W_conv[C_out*kernel], b_conv[C_out], W_fc[C_out*C], b_fc[C]
    magic = 0x54434E31  # TCN1
    header = struct.pack("<5i", magic, d, KERNEL, C_out, C)
    body = (
        mean_all.astype("<f4").tobytes() +
        std_all.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], kernel = hd[2], C_out = hd[3], C = hd[4];
    if (C < 1 || C > 256 || kernel != 3 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d + d + (long)C_out * kernel + C_out + (long)C_out * C + C;
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)C_out * kernel;
    const float *W_fc = b_conv + C_out;
    const float *b_fc = W_fc + (long)C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * C_out);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xnorm[64];
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // Conv + ReLU + Global Average Pooling
        int T = d - kernel + 1; // 62
        for (int c = 0; c < C_out; c++) {
            float sum = 0.0f;
            for (int t = 0; t < T; t++) {
                float val = b_conv[c];
                val += xnorm[t]   * W_conv[c * kernel + 0];
                val += xnorm[t+1] * W_conv[c * kernel + 1];
                val += xnorm[t+2] * W_conv[c * kernel + 2];
                if (val > 0.0f) sum += val;
            }
            feat[c] = sum / T;
        }

        // Linear
        for (int cl = 0; cl < C; cl++) {
            float s = b_fc[cl];
            for (int c = 0; c < C_out; c++) s += feat[c] * W_fc[c * C + cl];
            score[cl] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (score[cl] > score[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```