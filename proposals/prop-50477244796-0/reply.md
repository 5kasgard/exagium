```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies are local (spike, level shift, frequency change) in a 64-sample quantized sinusoid. A small CNN with kernel size 5 can detect these local patterns, while global max pooling provides translation invariance. The model has ~130 parameters, far fewer than label-linear's 16k, so it should train faster, infer faster, and generalize better on the 10% anomaly rate.  
Failure signal: If dev accuracy does not exceed label-linear, the anomalies may require longer-range context or the quantization destroys local differentiability.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single-threaded, numpy only.
Architecture: input (64,) -> normalize to [-1,1] -> Conv1d(16 filters, kernel=5, padding=2) -> ReLU -> GlobalMaxPool -> Linear(2) -> logits.
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=50.
Weights format: magic 0x434E4E31, d, F, K, C; then float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 42
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
FILTERS = 16
KERNEL = 5
PADDING = 2  # (KERNEL-1)//2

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
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5  # (n, d)

    rng = np.random.default_rng(SEED)
    # Conv weights: (F, 1, K) -> we store as (F, K)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL), size=(FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, dtype=np.float32)
    # FC weights: (F, C)
    fc_w = rng.normal(0, math.sqrt(2.0 / FILTERS), size=(FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # Conv: pad then sliding dot product
        # We'll implement as matrix multiplication for simplicity (since d=64, K=5, F=16)
        # Create padded input: (B, d + 2*PADDING)
        x_pad = np.pad(x, ((0,0), (PADDING, PADDING)), mode='constant')  # (B, d+2P)
        # For each filter, compute conv output (B, d)
        conv_out = np.zeros((B, FILTERS, d), dtype=np.float32)
        for f in range(FILTERS):
            w = conv_w[f]  # (K,)
            for i in range(d):
                conv_out[:, f, i] = np.dot(x_pad[:, i:i+KERNEL], w) + conv_b[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time
        pooled = np.max(relu_out, axis=2)  # (B, F)
        # FC
        logits = pooled @ fc_w + fc_b  # (B, C)
        return logits, pooled, relu_out, conv_out

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, relu_out, conv_out = forward(xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)  # (B, C)

            # Backprop
            # FC
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T  # (B, F)

            # Max pooling: gradient goes to max positions
            grad_relu = np.zeros_like(relu_out)
            for b in range(len(idx)):
                for f in range(FILTERS):
                    max_pos = np.argmax(relu_out[b, f])
                    grad_relu[b, f, max_pos] = grad_pooled[b, f]

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Conv weights
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(xb, ((0,0), (PADDING, PADDING)), mode='constant')
            for f in range(FILTERS):
                for i in range(d):
                    grad_conv_w[f] += np.dot(grad_conv[:, f, i], x_pad[:, i:i+KERNEL])
                    grad_conv_b[f] += grad_conv[:, f, i].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(d * sizeof(float));
    float *padded = malloc((d + 4) * sizeof(float));  // padding 2 each side
    float *conv_out = malloc(F * d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        for (int j = 0; j < d; j++) input[j] = (xi[j] - 127.5f) / 127.5f;

        // Pad with zeros (padding=2)
        memset(padded, 0, (d + 4) * sizeof(float));
        memcpy(padded + 2, input, d * sizeof(float));

        // Conv + ReLU, track max per filter
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            const float *w = conv_w + f * K;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += w[kk] * padded[t + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(input); free(padded); free(conv_out); free(pooled); free(logits);
    return 0;
}
```