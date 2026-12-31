```hypothesis
Family: label-cnn1d. A 1D CNN with 16 filters of size 5, ReLU, global max pooling, and a linear output. It captures local temporal patterns (spikes, level shifts, frequency changes) better than per-byte linear embeddings. If it fails to beat label-linear, the anomalies may be too global or the linear embeddings already suffice.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position byte normalization (64x256 lookup), conv1d (16 filters, kernel 5, ReLU),
global max pooling, dense to 2 classes. Adam lr=1e-3, L2=1e-4, batch=64, epochs=50."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
NUM_FILTERS = 16
KERNEL_SIZE = 5
NUM_CLASSES = 2
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    assert n == 4000  # train split

    rng = np.random.default_rng(SEED)

    # Per-position normalization: compute mean/std on training data
    means = X_bytes.mean(axis=0).astype(np.float32)
    stds = X_bytes.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    # Build lookup table: for each position j and byte value v, normalized float
    norm_table = ((np.arange(256, dtype=np.float32) - means[:, None]) / stds[:, None]).astype(np.float32)  # (d, 256)

    # Normalize input
    X = norm_table[np.arange(d), X_bytes.T].T  # (n, d)

    # Initialize weights
    # conv: (num_filters, kernel_size)
    scale = math.sqrt(6.0 / KERNEL_SIZE)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * scale).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # dense: (NUM_FILTERS, NUM_CLASSES)
    scale2 = math.sqrt(6.0 / NUM_FILTERS)
    dense_w = (rng.uniform(-1, 1, (NUM_FILTERS, NUM_CLASSES)) * scale2).astype(np.float32)
    dense_b = np.zeros(NUM_CLASSES, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):
        # z: (batch, d)
        batch = z.shape[0]
        # convolution
        out_len = d - KERNEL_SIZE + 1
        conv_out = np.zeros((batch, NUM_FILTERS, out_len), np.float32)
        for f in range(NUM_FILTERS):
            for i in range(out_len):
                conv_out[:, f, i] = z[:, i:i+KERNEL_SIZE] @ conv_w[f] + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pooling
        pooled = conv_out.max(axis=2)  # (batch, NUM_FILTERS)
        # dense
        logits = pooled @ dense_w + dense_b  # (batch, NUM_CLASSES)
        return logits, pooled, conv_out

    def softmax_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy)  # (batch, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = X[idx], y[idx]
            logits, pooled, conv_out = forward(z)
            g = softmax_grad(logits, yy)  # (batch, C)

            # dense gradients
            grad_dense_w = pooled.T @ g + L2 * dense_w
            grad_dense_b = g.sum(axis=0)

            # backprop through pooling and ReLU
            # pooled gradient: (batch, NUM_FILTERS)
            grad_pooled = g @ dense_w.T  # (batch, NUM_FILTERS)
            # max pooling gradient: route gradient to max positions
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(grad_pooled.shape[0]):
                for f in range(NUM_FILTERS):
                    max_pos = np.argmax(conv_out[b, f])
                    grad_conv_out[b, f, max_pos] = grad_pooled[b, f]
            # ReLU gradient
            grad_conv_out[conv_out <= 0] = 0

            # convolution gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                for i in range(d - KERNEL_SIZE + 1):
                    grad_conv_w[f] += (z[:, i:i+KERNEL_SIZE].T @ grad_conv_out[:, f, i])
                grad_conv_b[f] = grad_conv_out[:, f].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic, d, num_filters, kernel_size, num_classes
    header = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    # norm_table (d * 256 floats)
    body = norm_table.astype("<f4").tobytes()
    # conv_w (NUM_FILTERS * KERNEL_SIZE), conv_b (NUM_FILTERS)
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    # dense_w (NUM_FILTERS * NUM_CLASSES), dense_b (NUM_CLASSES)
    body += dense_w.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ( (long)d * 256 + (long)F * K + F + (long)F * C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *norm = (const float *)(hd + 5);
    const float *conv_w = norm + (long)d * 256;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * (d - K + 1));
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    int out_len = d - K + 1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input using lookup table
        for (int j = 0; j < d; j++) {
            input_f[j] = norm[(long)j * 256 + xi[j]];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += input_f[t + kk] * w[kk];
                }
                conv_out[(long)f * out_len + t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[(long)f * out_len + t];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * dense_w[(long)f * C + c];
            }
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