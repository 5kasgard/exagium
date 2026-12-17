```hypothesis
Family: label-cnn1d — a tiny 1D CNN with shared byte embeddings (E=4), 8 filters of width 3, global max‑pooling, and a 2‑class linear head.  
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns; a convolutional architecture captures translation‑invariant features with far fewer parameters (≈1.1k) and less inference work than a per‑position MLP.  
Failure signal: Dev accuracy ≤ label‑linear or instructions/item > 2× label‑linear.
```

```python
"""label-cnn1d: 1D CNN with shared embeddings, global max-pool, linear head.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 4          # embedding dimension
F = 8          # number of filters
KERNEL = 3     # filter width
LR = 3e-3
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
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0/(KERNEL*E)), (F, KERNEL, E)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0/F), (F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    param_names = ['emb', 'conv_w', 'conv_b', 'lin_w', 'lin_b']
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_bytes[idx]          # (B, 64) uint8
            yy = y[idx]               # (B,)
            B = len(yy)

            # Forward
            # Embedding lookup: (B, 64, E)
            x_emb = emb[x]            # (B, 64, E)

            # Convolution: valid, stride 1 -> (B, 62, F)
            conv_out = np.zeros((B, 64-KERNEL+1, F), np.float32)
            for f in range(F):
                for k in range(KERNEL):
                    conv_out[:, :, f] += x_emb[:, k:k+64-KERNEL+1, :] @ conv_w[f, k, :]
            conv_out += conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling over time -> (B, F)
            pool_out = relu_out.max(axis=1)
            # Linear
            logits = pool_out @ lin_w + lin_b  # (B, 2)

            # Softmax cross-entropy loss and gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, 2)

            # Backward linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T  # (B, F)

            # Backward max pooling
            grad_relu = np.zeros_like(relu_out)
            # For each batch and filter, find argmax over time
            argmax_t = relu_out.argmax(axis=1)  # (B, F)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, argmax_t[b, f], f] = grad_pool[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            grad_x_emb = np.zeros_like(x_emb)
            for f in range(F):
                for k in range(KERNEL):
                    # grad_conv_w[f, k] = sum_b sum_t grad_conv[b,t,f] * x_emb[b, t+k]
                    grad_conv_w[f, k] = grad_conv[:, :, f].T @ x_emb[:, k:k+64-KERNEL+1, :]  # (E,)
                    grad_conv_w[f, k] += L2 * conv_w[f, k]
                    # grad_x_emb[b, t+k] += grad_conv[b,t,f] * conv_w[f,k]
                    grad_x_emb[:, k:k+64-KERNEL+1, :] += grad_conv[:, :, f][:, :, None] * conv_w[f, k]

            # Backward embedding (accumulate gradients for each byte value)
            grad_emb = np.zeros_like(emb)
            # x is (B,64) uint8, grad_x_emb is (B,64,E)
            # We can use np.add.at for accumulation
            np.add.at(grad_emb, x, grad_x_emb)

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6I", magic, E, F, KERNEL, d, C)
    # Flatten in order: emb, conv_w, conv_b, lin_w, lin_b
    flat = b""
    flat += emb.astype("<f4").tobytes()
    flat += conv_w.astype("<f4").tobytes()
    flat += conv_b.astype("<f4").tobytes()
    flat += lin_w.astype("<f4").tobytes()
    flat += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + flat)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], F = hd[2], KERNEL = hd[3], d = hd[4], C = hd[5];
    if (d != 64 || C != 2 || KERNEL != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected float count
    long exp_floats = 256L*E + F*KERNEL*E + F + F*C + C;
    if (nw != 24 + exp_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *fp = (float *)(wb + 24);
    float *emb = fp; fp += 256*E;
    float *conv_w = fp; fp += F*KERNEL*E;
    float *conv_b = fp; fp += F;
    float *lin_w = fp; fp += F*C;
    float *lin_b = fp;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float *x_emb = malloc(64 * E * sizeof(float));
    float *conv_out = malloc(62 * F * sizeof(float)); // 64-3+1 = 62
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) x_emb[t*E + j] = e[j];
        }

        // Convolution + bias
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * KERNEL * E;
            for (int t = 0; t < 62; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    const float *xk = x_emb + (t+kk)*E;
                    const float *wk = wf + kk*E;
                    for (int j = 0; j < E; j++) sum += xk[j] * wk[j];
                }
                conv_out[t*F + f] = sum;
            }
        }

        // ReLU + global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < 62; t++) {
                float v = conv_out[t*F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv > 0 ? maxv : 0;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[f*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pool_out); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```