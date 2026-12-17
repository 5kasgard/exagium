```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, global max‑pool, linear head).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per‑position model cannot capture. A small convolutional layer with ReLU and max‑pooling detects these motifs efficiently.  
Failure signal: If dev accuracy does not exceed label‑linear by ≥1 % the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input 64 bytes -> normalize to [-1,1] -> Conv1D(8 filters, kernel 5, pad 2) -> ReLU
-> GlobalMaxPool -> Linear(8->2) -> logits. Adam lr=1e-3, L2=1e-4, batch 64, epochs 30.
Weights format: magic 0x434E4E31, d, num_filters, kernel_size, num_classes; then float32
conv_W[filters,kernel], conv_b[filters], fc_W[filters,classes], fc_b[classes] (little-endian)."""
import json, struct, sys, math

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
NUM_FILTERS = 8
KERNEL_SIZE = 5
PAD = KERNEL_SIZE // 2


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
    num_classes = card["classes"]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W = rng.normal(0, np.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fc_W = rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, num_classes)).astype(np.float32)
    fc_b = np.zeros(num_classes, dtype=np.float32)
    params = [W, b, fc_W, fc_b]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            x_pad = np.pad(x_batch, ((0, 0), (PAD, PAD)), mode='constant')
            windows = np.lib.stride_tricks.sliding_window_view(x_pad, window_shape=KERNEL_SIZE, axis=1)  # (B, 64, 5)
            conv_out = np.einsum('bij,fj->bif', windows, W) + b          # (B, 64, 8)
            h = np.maximum(conv_out, 0)
            pool = np.max(h, axis=1)                                    # (B, 8)
            argmax = np.argmax(h, axis=1)                               # (B, 8)
            logits = pool @ fc_W + fc_b                                 # (B, 2)

            # Softmax cross-entropy
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            ce_loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
            l2_loss = 0.5 * L2 * (np.sum(W * W) + np.sum(fc_W * fc_W))
            # loss = ce_loss + l2_loss  # not used further

            # Backward
            dlogits = probs.copy()
            dlogits[np.arange(B), y_batch] -= 1.0
            dlogits /= B

            dfc_W = pool.T @ dlogits + L2 * fc_W
            dfc_b = np.sum(dlogits, axis=0)
            dpool = dlogits @ fc_W.T                                    # (B, 8)

            dh = np.zeros_like(h)
            for i in range(B):
                for f in range(NUM_FILTERS):
                    dh[i, argmax[i, f], f] = dpool[i, f]

            dconv = dh * (conv_out > 0)
            dW = np.einsum('bif,bij->fj', dconv, windows) + L2 * W
            db = np.sum(dconv, axis=(0, 1))

            grads = [dW, db, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, num_classes)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, num_filters, kernel_size, num_classes
 *   float32 conv_W[num_filters][kernel_size], conv_b[num_filters],
 *           fc_W[num_filters][num_classes], fc_b[num_classes] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], num_classes = hd[4];
    if (d != 64 || num_filters != 8 || kernel_size != 5 || num_classes != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    size_t expected = 20 +
        4 * (num_filters * kernel_size + num_filters + num_filters * num_classes + num_classes);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_W = (const float *)(hd + 5);
    const float *conv_b = conv_W + num_filters * kernel_size;
    const float *fc_W = conv_b + num_filters;
    const float *fc_b = fc_W + num_filters * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float max_val[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            x_norm[j] = (xi[j] - 127.5f) / 127.5f;

        for (int f = 0; f < num_filters; f++) max_val[f] = -INFINITY;

        for (int f = 0; f < num_filters; f++) {
            for (int p = 0; p < d; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = p + kk - 2;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += conv_W[f * kernel_size + kk] * val;
                }
                if (sum < 0) sum = 0.0f;               // ReLU
                if (sum > max_val[f]) max_val[f] = sum;
            }
        }

        logits[0] = fc_b[0]; logits[1] = fc_b[1];
        for (int f = 0; f < num_filters; f++) {
            logits[0] += max_val[f] * fc_W[f * num_classes + 0];
            logits[1] += max_val[f] * fc_W[f * num_classes + 1];
        }
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```