```hypothesis
Family: label-conv1 (tiny 3x3 conv + GAP + linear). The 8x8 digit images have strong local spatial structure that a linear model ignores; a single 3x3 conv layer with 8 filters captures strokes and corners, then global average pooling gives translation invariance before a 10-way linear head. With ~170 params it should exceed label-linear's 0.9613 at similar or lower latency. Failure: dev accuracy < 0.965 or > 8000 Ir/item.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
H = 8
K = 3
C = 10
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n, d = X.shape
    assert d == 64

    tune_size = n // 5
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]

    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd).reshape(-1, 8, 8)

    X_train_n = normalize(X_train)
    X_tune_n = normalize(X_tune)

    rng = np.random.default_rng(SEED)
    conv_W = (rng.uniform(-1, 1, (H, K, K)) * math.sqrt(6.0 / (K * K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_W = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    best_acc = 0
    best_epoch = 0
    best_params = None

    n_train = len(X_train)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))

    for epoch in range(max_epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            x = X_train_n[idx]
            yy = y_train[idx]
            B = x.shape[0]

            patches = np.lib.stride_tricks.sliding_window_view(x, (K, K), axis=(1, 2)).reshape(B, 36, K * K)
            conv_out = patches @ conv_W.reshape(K * K, H) + conv_b
            relu_out = np.maximum(conv_out, 0)
            gap_out = relu_out.mean(axis=1)
            logits = gap_out @ fc_W + fc_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_fc_W = gap_out.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_W.T
            grad_relu = grad_gap[:, None, :] / 36.0
            grad_relu *= (conv_out > 0)
            grad_conv_W = patches.transpose(0, 2, 1) @ grad_relu
            grad_conv_W = grad_conv_W.sum(axis=0) + L2 * conv_W
            grad_conv_b = grad_relu.sum(axis=(0, 1))

            grads = [grad_conv_W.reshape(H, K, K), grad_conv_b, grad_fc_W, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        patches_t = np.lib.stride_tricks.sliding_window_view(X_tune_n, (K, K), axis=(1, 2)).reshape(-1, 36, K * K)
        conv_out_t = patches_t @ conv_W.reshape(K * K, H) + conv_b
        relu_out_t = np.maximum(conv_out_t, 0)
        gap_out_t = relu_out_t.mean(axis=1)
        logits_t = gap_out_t @ fc_W + fc_b
        pred_t = logits_t.argmax(axis=1)
        acc = (pred_t == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    mu_full = X.mean(axis=0).astype(np.float32)
    sd_full = X.std(axis=0).astype(np.float32)
    sd_full[sd_full == 0] = 1.0
    X_full_n = ((X.astype(np.float32) - mu_full) / sd_full).reshape(-1, 8, 8)

    rng = np.random.default_rng(SEED)
    conv_W = (rng.uniform(-1, 1, (H, K, K)) * math.sqrt(6.0 / (K * K))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_W = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n_full = len(X)
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            x = X_full_n[idx]
            yy = y[idx]
            B = x.shape[0]

            patches = np.lib.stride_tricks.sliding_window_view(x, (K, K), axis=(1, 2)).reshape(B, 36, K * K)
            conv_out = patches @ conv_W.reshape(K * K, H) + conv_b
            relu_out = np.maximum(conv_out, 0)
            gap_out = relu_out.mean(axis=1)
            logits = gap_out @ fc_W + fc_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_fc_W = gap_out.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_W.T
            grad_relu = grad_gap[:, None, :] / 36.0
            grad_relu *= (conv_out > 0)
            grad_conv_W = patches.transpose(0, 2, 1) @ grad_relu
            grad_conv_W = grad_conv_W.sum(axis=0) + L2 * conv_W
            grad_conv_b = grad_relu.sum(axis=(0, 1))

            grads = [grad_conv_W.reshape(H, K, K), grad_conv_b, grad_fc_W, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    conv_W_f, conv_b_f, fc_W_f, fc_b_f = params
    magic = 0x434E5631
    header = struct.pack("<5i", magic, d, H, C, K)
    body = header
    body += mu_full.astype("<f4").tobytes()
    body += sd_full.astype("<f4").tobytes()
    body += conv_W_f.astype("<f4").tobytes()
    body += conv_b_f.astype("<f4").tobytes()
    body += fc_W_f.astype("<f4").tobytes()
    body += fc_b_f.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(body)


if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 10 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)d * 8 + (long)H * K * K * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + H * K * K;
    const float *fc_W = conv_b + H;
    const float *fc_b = fc_W + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float img[64];
    float conv_out[36 * 8];
    float gap_out[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) img[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < H; f++) {
            for (int py = 0; py < 6; py++) {
                for (int px = 0; px < 6; px++) {
                    float acc = conv_b[f];
                    for (int ky = 0; ky < K; ky++) {
                        for (int kx = 0; kx < K; kx++) {
                            int iy = py + ky;
                            int ix = px + kx;
                            float val = img[iy * 8 + ix];
                            float w = conv_W[f * K * K + ky * K + kx];
                            acc += val * w;
                        }
                    }
                    if (acc < 0) acc = 0;
                    conv_out[(py * 6 + px) * H + f] = acc;
                }
            }
        }

        for (int f = 0; f < H; f++) {
            float sum = 0;
            for (int p = 0; p < 36; p++) sum += conv_out[p * H + f];
            gap_out[f] = sum / 36.0f;
        }

        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < H; f++) acc += gap_out[f] * fc_W[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```