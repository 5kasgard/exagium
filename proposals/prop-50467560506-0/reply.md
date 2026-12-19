```hypothesis
Family label-conv1d: a tiny 1D CNN (16 filters, kernel 5, ReLU, global average pooling, linear) that learns local temporal patterns (spikes, level shifts, frequency changes) invariant to position. The sinusoidal anomalies are translation-invariant, so convolution should outperform per-sample linear features. If dev accuracy does not beat label-linear by ≥0.5 pp, the extra parameters are not justified.
```

```python
"""label-conv1d: 1D convolutional net for fixed-length byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: input (64,) -> normalize (global mean/std) -> Conv1D(16, kernel=5, padding='same') -> ReLU
-> GlobalAvgPool -> Linear(2) -> logits.
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=30, early stopping on last 20% tuning split.
Weights format (little-endian):
  magic(0x54434E31), d, C, num_filters, kernel_size,
  mean, std (float32),
  conv_w[num_filters, kernel_size], conv_b[num_filters],
  lin_w[num_filters, C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
NUM_FILTERS, KERNEL_SIZE = 16, 5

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
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and C == 2 and NUM_FILTERS == 16 and KERNEL_SIZE == 5

    # split: last 20% for tuning
    n = len(X_bytes)
    split = int(0.8 * n)
    X_tr, X_val = X_bytes[:split], X_bytes[split:]
    y_tr, y_val = y[:split], y[split:]

    # global normalization
    mean = X_tr.mean().astype(np.float32)
    std = X_tr.std().astype(np.float32)
    if std == 0:
        std = 1.0
    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_tr_n = normalize(X_tr)
    X_val_n = normalize(X_val)

    rng = np.random.default_rng(SEED)
    # He init for conv, Xavier for linear
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X, training=True):
        # X: (N, d)
        N = X.shape[0]
        # conv: same padding -> output (N, d, NUM_FILTERS)
        pad = KERNEL_SIZE // 2
        X_pad = np.pad(X, ((0,0),(pad,pad)), mode='constant')
        conv_out = np.zeros((N, d, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += X_pad[:, k:k+d] * conv_w[f, k]
        conv_out += conv_b
        h = np.maximum(conv_out, 0)  # ReLU
        # global average pooling
        pooled = h.mean(axis=1)  # (N, NUM_FILTERS)
        logits = pooled @ lin_w + lin_b
        return logits, pooled, h, conv_out

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        N = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        return probs / N

    best_val_acc = -1
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr_n))
        for s in range(0, len(X_tr_n), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr_n[idx], y_tr[idx]
            logits, pooled, h, conv_out = forward(xb)
            g = loss_grad(logits, yb)  # (B, C)
            # linear grads
            lin_w_grad = pooled.T @ g + L2 * lin_w
            lin_b_grad = g.sum(axis=0)
            # pool grad
            g_pool = g @ lin_w.T  # (B, NUM_FILTERS)
            # ReLU grad
            g_relu = g_pool[:, None, :] * (h > 0)  # (B, d, NUM_FILTERS)
            # conv grads
            conv_w_grad = np.zeros_like(conv_w)
            conv_b_grad = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                conv_b_grad[f] = g_relu[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    x_pad_k = np.pad(xb, ((0,0),(pad,pad)), mode='constant')[:, k:k+d]
                    conv_w_grad[f, k] = (x_pad_k * g_relu[:, :, f]).sum()
            conv_w_grad += L2 * conv_w
            grads = [conv_w_grad, conv_b_grad, lin_w_grad, lin_b_grad]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _, _, _ = forward(X_val_n)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data with same epochs (using best early-stopping epoch would require storing epoch count;
    # instead we just keep the best params from the split training, which is deterministic)
    conv_w, conv_b, lin_w, lin_b = best_params

    # pack weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    body = struct.pack("<2f", mean, std)
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += lin_w.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], num_filters = hd[3], kernel_size = hd[4];
    if (d != 64 || C != 2 || num_filters != 16 || kernel_size != 5) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    const float *ptr = (const float *)(hd + 5);
    float mean = ptr[0], std = ptr[1];
    ptr += 2;
    const float *conv_w = ptr; ptr += (long)num_filters * kernel_size;
    const float *conv_b = ptr; ptr += num_filters;
    const float *lin_w = ptr; ptr += (long)num_filters * C;
    const float *lin_b = ptr; ptr += C;
    long expected = 20 + 4L * (2 + (long)num_filters * kernel_size + num_filters + (long)num_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    // precompute normalization lookup
    float norm_lut[256];
    for (int i = 0; i < 256; i++) norm_lut[i] = (i - mean) / std;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int pad = kernel_size / 2;
    float *conv_out = malloc(sizeof(float) * d * num_filters);
    float *pooled = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize input
        float x_n[64];
        for (int j = 0; j < d; j++) x_n[j] = norm_lut[xi[j]];

        // convolution with same padding (zero-padded)
        for (int f = 0; f < num_filters; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_n[idx] : 0.0f;
                    sum += val * conv_w[f * kernel_size + kk];
                }
                conv_out[t * num_filters + f] = sum > 0 ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * num_filters + f];
            pooled[f] = sum / d;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < num_filters; f++) sum += pooled[f] * lin_w[f * C + c];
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