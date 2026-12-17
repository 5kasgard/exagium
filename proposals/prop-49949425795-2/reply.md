```hypothesis
Family: label-conv1d — a tiny 1D CNN with global max-pooling.
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a width-5 convolution with 8 filters and max-pooling can detect them better than per-position linear weights, while adding only ~200 parameters and a few hundred FLOPs per item.
Failure: If dev accuracy ≤ label-linear or inference cost exceeds ~2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 5  # odd, so padding = KERNEL_SIZE//2
PADDING = KERNEL_SIZE // 2
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split for tuning: last 20% (file order)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Per-position normalization on training set
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mu) / sd

    Xn_train = normalize(X_train)
    Xn_val = normalize(X_val)

    # Add channel dimension for conv: (N, 1, d)
    Xn_train = Xn_train[:, None, :]
    Xn_val = Xn_val[:, None, :]

    rng = np.random.default_rng(SEED)
    # Conv weights: (num_filters, 1, kernel_size)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, 1, KERNEL_SIZE)) *
              math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Linear weights: (num_filters, num_classes)
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, NUM_CLASSES)) *
             math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_lin = np.zeros(NUM_CLASSES, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv_forward(x):  # x: (N, 1, d)
        N = x.shape[0]
        out_len = d
        out = np.zeros((N, NUM_FILTERS, out_len), np.float32)
        for f in range(NUM_FILTERS):
            w = W_conv[f, 0]
            for t in range(out_len):
                s = b_conv[f]
                for k in range(KERNEL_SIZE):
                    idx = t + k - PADDING
                    if 0 <= idx < d:
                        s += w[k] * x[:, 0, idx]
                out[:, f, t] = s
        return np.maximum(out, 0)  # ReLU

    def forward(x):
        h = conv_forward(x)          # (N, F, d)
        pooled = h.max(axis=2)       # (N, F)
        logits = pooled @ W_lin + b_lin
        return logits, pooled, h

    def softmax_grad(logits, y):
        # logits: (N, C)
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs.astype(np.float32) / len(y)

    t = 0
    best_val = 0.0
    for epoch in range(EPOCHS):
        order = rng.permutation(len(Xn_train))
        for s in range(0, len(Xn_train), BATCH):
            idx = order[s:s + BATCH]
            xb = Xn_train[idx]
            yb = y_train[idx]

            logits, pooled, h = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)

            # Linear grads
            grad_W_lin = pooled.T @ g + L2 * W_lin
            grad_b_lin = g.sum(axis=0)

            # Backprop through pooling (max)
            grad_pooled = g @ W_lin.T  # (B, F)
            grad_h = np.zeros_like(h)
            for i in range(BATCH):
                for f in range(NUM_FILTERS):
                    t_max = h[i, f].argmax()
                    grad_h[i, f, t_max] = grad_pooled[i, f]

            # Backprop through ReLU
            grad_h[h <= 0] = 0

            # Conv grads
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    idx_in = np.arange(d) + k - PADDING
                    mask = (idx_in >= 0) & (idx_in < d)
                    if not mask.any():
                        continue
                    x_slice = xb[:, 0, idx_in[mask]]
                    grad_W_conv[f, 0, k] = (x_slice * grad_h[:, f, mask]).sum() + L2 * W_conv[f, 0, k]
                grad_b_conv[f] = grad_h[:, f].sum()

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        val_logits, _, _ = forward(Xn_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on all data with best hyperparameters (same epochs, but we can just keep best_params)
    # For simplicity, we use the best_params from validation.
    W_conv, b_conv, W_lin, b_lin = best_params

    # Pack weights: magic, d, num_filters, kernel_size, num_classes, mu[d], sd[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int P = K / 2;
    // Expected size: 20 + 4*(d + d + F*K + F + F*C + C)
    long expected = 20 + 4L * (d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;                 // [F][K]
    const float *b_conv = W_conv + F * K;         // [F]
    const float *W_lin = b_conv + F;              // [F][C]
    const float *b_lin = W_lin + F * C;           // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float b = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - P;
                    if (idx >= 0 && idx < d) sum += w[kk] * in_buf[idx];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```