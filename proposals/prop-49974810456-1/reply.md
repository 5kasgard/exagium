```hypothesis
Family: label-cnn1d (1D convolutional network with embedding layer, ReLU, global max pooling, and linear classifier).
Reason: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture. A small CNN with kernel size 3 and 16 filters can detect these patterns efficiently while keeping inference cost low.
Failure indicator: If dev accuracy does not exceed the majority baseline (90%) or is not higher than label-linear (which typically reaches ~95% on similar tasks), the family offers no advantage.
```

```python
"""label-cnn1d: 1D CNN with embedding, ReLU, global max pooling, linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys, os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all train)
F = 16          # number of filters
K = 3           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x434E4E31  # 'CNN1' in little-endian bytes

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
    C = card["classes"]
    assert d == 64 and C == 2 and K <= d

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-0.1, 0.1, (F, K, 256))).astype(np.float32)
    bias_conv = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, bias_conv, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (batch, d)
            yy = y[idx]         # (batch,)
            batch_size = len(yy)

            # Forward pass
            # conv_out: (batch, F, d-K+1)
            conv_out = np.zeros((batch_size, F, d - K + 1), dtype=np.float32)
            for f in range(F):
                for p in range(d - K + 1):
                    # sum over kernel positions
                    acc = bias_conv[f]
                    for k in range(K):
                        acc += emb[f, k, x[:, p + k]]
                    conv_out[:, f, p] = acc

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling (first max wins)
            max_pos = np.argmax(relu_out, axis=2)          # (batch, F)
            max_val = np.take_along_axis(relu_out, max_pos[:, :, None], axis=2).squeeze(axis=2)  # (batch, F)

            # Linear layer
            logits = max_val @ W2 + b2                     # (batch, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(batch_size), yy] -= 1.0
            grad_logits = (probs / batch_size).astype(np.float32)   # (batch, C)

            # Backward: linear
            grad_W2 = max_val.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)

            grad_max_val = grad_logits @ W2.T               # (batch, F)

            # Backward: max pooling (route gradient to first max position)
            grad_relu = np.zeros_like(relu_out)
            for b in range(batch_size):
                for f in range(F):
                    p = max_pos[b, f]
                    grad_relu[b, f, p] = grad_max_val[b, f]

            # Backward: ReLU
            grad_relu *= (relu_out > 0)

            # Backward: convolution (emb and bias_conv)
            grad_bias_conv = grad_relu.sum(axis=(0, 2))
            grad_emb = np.zeros_like(emb)
            for f in range(F):
                for k in range(K):
                    # x_slice: (batch, d-K+1) -> x[:, k:k+d-K+1]
                    x_slice = x[:, k:k + d - K + 1].ravel()
                    grads = grad_relu[:, f, :].ravel()
                    np.add.at(grad_emb[f, k], x_slice, grads)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_bias_conv, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += bias_conv.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    if (d != 64 || C != 2 || K > d || F <= 0 || F > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 20L + (long)F * K * 256 * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *bias_conv = emb + (long)F * K * 256;
    const float *W2 = bias_conv + F;
    const float *b2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(sizeof(float) * F);
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convolution + ReLU + global max pooling
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p <= d - K; p++) {
                float sum = bias_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int byte_val = xi[p + kk];
                    sum += emb[((long)f * K + kk) * 256 + byte_val];
                }
                if (sum > max_val) max_val = sum;
            }
            pool[f] = max_val > 0.0f ? max_val : 0.0f;
        }

        // Linear layer
        float logit0 = b2[0], logit1 = b2[1];
        for (int f = 0; f < F; f++) {
            logit0 += pool[f] * W2[(long)f * C + 0];
            logit1 += pool[f] * W2[(long)f * C + 1];
        }
        best = (logit1 > logit0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```