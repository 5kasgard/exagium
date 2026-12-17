```hypothesis
Family: label-conv1d – a 1D convolutional network with shared byte embedding, ReLU, global max-pooling, and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small kernel convolution over a shared embedding can detect them more effectively than a position-wise linear model while keeping parameters low.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies may not be locally discriminative or the model capacity (embedding=16, filters=32, kernel=3) is insufficient.
```

```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared embedding (256 x E) -> Conv1D (F filters, kernel K, ReLU) -> global max-pool -> linear (C classes).
Deterministic (seed 1), single-thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

E = 16          # embedding dimension
F = 32          # number of conv filters
K = 3           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of loss w.r.t. logits (batch, C)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot for labels
    y_onehot = np.eye(C, dtype=np.float32)[y]

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]
            B = len(idx)

            # Forward
            # Embedding lookup: (B, d, E)
            emb_seq = embed[xb]        # (B, d, E)
            # Conv1D valid: (B, d-K+1, F)
            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += emb_seq[:, k:k + d - K + 1] @ conv_w[f, :, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling: (B, F)
            pool_out = relu_out.max(axis=1)
            pool_argmax = relu_out.argmax(axis=1)  # (B, F)
            # Linear
            logits = pool_out @ lin_w + lin_b        # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)

            # Backward
            # Linear
            grad_lin_w = pool_out.T @ grad_logits / B + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0) / B
            grad_pool = grad_logits @ lin_w.T        # (B, F)

            # Max pooling: scatter gradient to argmax positions
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, pool_argmax[b, f], f] = grad_pool[b, f]

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Conv weights and bias
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 1)) / B
            grad_emb_seq = np.zeros_like(emb_seq)
            for f in range(F):
                for k in range(K):
                    # grad_conv_w[f, :, k] = emb_seq[:, k:k+d-K+1].T @ grad_conv[:, :, f] / B
                    grad_conv_w[f, :, k] = (emb_seq[:, k:k + d - K + 1].transpose(0, 2, 1) @ grad_conv[:, :, f]).sum(axis=0) / B
                    grad_emb_seq[:, k:k + d - K + 1] += grad_conv[:, :, f, None] @ conv_w[f, :, k][None, None, :]

            grad_conv_w += L2 * conv_w

            # Embedding: accumulate gradients per byte value
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, xb, grad_emb_seq)  # xb (B,d) indices, grad_emb_seq (B,d,E)
            grad_embed /= B
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434F4E56 ("CONV")
    # int32: d, E, F, K, C
    # float32: embed[256*E], conv_w[F*E*K], conv_b[F], lin_w[F*C], lin_b[C]
    header = struct.pack("<5i", 0x434F4E56, d, E, F, K, C)
    # Note: we have 5 ints after magic? Actually magic + 5 ints = 6 ints. Let's do magic, d, E, F, K, C.
    header = struct.pack("<6i", 0x434F4E56, d, E, F, K, C)
    body = (embed.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 16 || F != 32 || K != 3 || C != 2) {
        fprintf(stderr, "unexpected model dimensions\n"); return 3;
    }
    long expected = 24 + 4L * (256L * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int *pool_argmax = malloc(F * sizeof(int));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = embed + xi[t] * E;
            memcpy(emb_seq + t * E, e, E * sizeof(float));
        }

        // Conv1D valid + ReLU, track max for pooling
        for (int f = 0; f < F; f++) {
            pool_out[f] = -INFINITY;
            pool_argmax[f] = -1;
            for (int t = 0; t < d - K + 1; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb_seq + (t + kk) * E;
                    const float *w = conv_w + ((f * E + 0) * K + kk); // stride: [F][E][K]
                    for (int c = 0; c < E; c++) {
                        sum += e[c] * w[c * K];
                    }
                }
                float val = sum > 0 ? sum : 0;
                conv_out[t * F + f] = val;
                if (val > pool_out[f]) {
                    pool_out[f] = val;
                    pool_argmax[f] = t;
                }
            }
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(conv_out); free(pool_out); free(logits); free(pool_argmax);
    if (x) free(x);
    free(hd);
    return 0;
}
```