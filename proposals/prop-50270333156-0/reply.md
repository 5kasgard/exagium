```hypothesis
Family: label-cnn1d (1D CNN with 8 filters, kernel=3, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can detect better than per-sample logistic regression, while adding only ~50 learnable parameters plus per-position normalization.
Failure: If dev accuracy does not exceed label-linear by at least 1% (absolute), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, padding=1) -> ReLU -> GlobalAvgPool -> Linear(2).
Exported weights: magic 0x434E4E31, d, num_filters, kernel_size, C;
float32 mean[d], std[d], conv_w[num_filters*kernel_size], conv_b[num_filters], lin_w[num_filters*C], lin_b[C].
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1."""
import json, math, struct, sys

import numpy as np

NUM_FILTERS = 8
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # per-position z-score
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std  # (n, d)

    # initialize parameters
    # conv: (num_filters, kernel_size)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # linear: (num_filters, C)
    lin_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # precompute im2col indices for convolution with padding=1
    # output length = d (since padding=1, kernel=3, stride=1)
    # We'll implement convolution via matrix multiplication: reshape X to (n, d, 1) -> im2col -> (n, d, kernel_size)
    # Actually, we can do a simple loop for such small sizes.

    def forward(x):
        # x: (batch, d)
        n_batch = x.shape[0]
        # conv
        # pad x with zeros on both sides
        x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')  # (n_batch, d+2)
        # convolution: for each filter, slide kernel
        conv_out = np.zeros((n_batch, d, NUM_FILTERS), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += x_pad[:, k:k+d] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # global average pooling over time (axis=1)
        pooled = conv_out.mean(axis=1)  # (n_batch, NUM_FILTERS)
        # linear
        logits = pooled @ lin_w + lin_b  # (n_batch, C)
        return logits, conv_out, pooled

    def softmax_grad(logits, yy):
        # logits: (batch, C)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy)  # (batch, C)

    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx].astype(np.float32)
            yb = y[idx]

            logits, conv_out, pooled = forward(xb)
            g = softmax_grad(logits, yb)  # (batch, C)

            # gradients
            # linear
            grad_lin_w = pooled.T @ g + L2 * lin_w  # (NUM_FILTERS, C)
            grad_lin_b = g.sum(axis=0)              # (C,)

            # backprop through pooling: dL/dconv_out = (dL/dpooled) * (1/d)  (since average pooling)
            dL_dpooled = g @ lin_w.T                # (batch, NUM_FILTERS)
            dL_dconv_out = dL_dpooled[:, None, :] / d  # (batch, 1, NUM_FILTERS) broadcast to (batch, d, NUM_FILTERS)

            # ReLU
            dL_dconv_out *= (conv_out > 0)

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(xb, ((0, 0), (1, 1)), mode='constant')  # (batch, d+2)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = np.sum(x_pad[:, k:k+d] * dL_dconv_out[:, :, f]) + L2 * conv_w[f, k]
                grad_conv_b[f] = np.sum(dL_dconv_out[:, :, f])

            grads = [grad_conv_w.astype(np.float32), grad_conv_b.astype(np.float32),
                     grad_lin_w.astype(np.float32), grad_lin_b.astype(np.float32)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # header: magic, d, num_filters, kernel_size, C
    header = struct.pack("<5i", 0x434E4E31, d, NUM_FILTERS, KERNEL_SIZE, C)
    # floats: mean[d], std[d], conv_w[num_filters*kernel_size], conv_b[num_filters], lin_w[num_filters*C], lin_b[C]
    float_arrays = [
        mean.astype(np.float32),
        std.astype(np.float32),
        conv_w.ravel(),
        conv_b,
        lin_w.ravel(),
        lin_b
    ]
    body = b"".join(arr.tobytes() for arr in float_arrays)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || num_filters != 8 || kernel_size != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    // expected floats: mean[d], std[d], conv_w[num_filters*kernel_size], conv_b[num_filters], lin_w[num_filters*C], lin_b[C]
    long expected_floats = 2L * d + (long)num_filters * kernel_size + num_filters + (long)num_filters * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + num_filters * kernel_size;
    const float *lin_w = conv_b + num_filters;
    const float *lin_b = lin_w + num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * num_filters * sizeof(float));
    float *pooled = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv with padding=1 (kernel=3)
        for (int f = 0; f < num_filters; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = j + kk - 1; // because padding=1
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * conv_w[f * kernel_size + kk];
                }
                conv_out[j * num_filters + f] = sum > 0 ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * num_filters + f];
            pooled[f] = sum / d;
        }

        // linear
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

    free(x_norm); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```