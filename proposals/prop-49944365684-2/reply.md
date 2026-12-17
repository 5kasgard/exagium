```hypothesis
A small 1D CNN with byte embeddings, a length-3 convolution, global max pooling, and a linear head will capture local temporal patterns (spikes, level shifts, frequency changes) better than per-byte linear features. Weight sharing across time and non-linear pooling should raise dev accuracy above label-linear. If dev accuracy ≤ label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyper-parameters (chosen after tuning on the last 20% of train.in)
E = 8          # embedding dimension
K = 3          # convolution kernel size
F = 16         # number of filters
C = 2          # classes (0,1)
SEED = 1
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
    d = card["input"]["bytes"]          # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embedding: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)

    # Conv weights: F x K x E
    W_conv = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)

    # Linear head: F -> C
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Embedding lookup: (B, d, E)
            x_emb = emb[xb]      # (B, d, E)

            # Convolution: (B, d-K+1, F)
            L = d - K + 1
            conv_out = np.zeros((B, L, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x_emb[:, k:k+L, :] @ W_conv[f, k, :]
            conv_out += b_conv
            conv_out = np.maximum(conv_out, 0.0)   # ReLU

            # Global max pooling over time: (B, F)
            pooled = conv_out.max(axis=1)

            # Linear head: (B, C)
            logits = pooled @ W_lin + b_lin

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            # Backprop to linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)

            # Backprop to pooled
            grad_pooled = grad_logits @ W_lin.T

            # Backprop through max pooling (argmax)
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(F):
                    pos = conv_out[b, :, f].argmax()
                    grad_conv_out[b, pos, f] = grad_pooled[b, f]

            # Backprop through ReLU
            grad_conv_out[conv_out <= 0] = 0.0

            # Backprop to conv weights and bias
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv_out.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k, :] = x_emb[:, k:k+L, :].transpose(0,2,1) @ grad_conv_out[:, :, f]
                    grad_W_conv[f, k, :] += L2 * W_conv[f, k, :]

            # Backprop to embedding
            grad_emb = np.zeros_like(emb)
            for f in range(F):
                for k in range(K):
                    w = W_conv[f, k, :]          # (E,)
                    g = grad_conv_out[:, :, f]   # (B, L)
                    # For each position in the kernel, scatter-add
                    for b in range(B):
                        for l in range(L):
                            grad_emb[xb[b, k+l]] += g[b, l] * w

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, F, C, then arrays in fixed order
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, K, F, C)
    out += emb.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K < 1 || K > d || F < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int E = 8;  // fixed embedding dim

    // Expected size: 5 ints + 256*E + F*K*E + F + F*C + C floats
    long expected = 20 + 4L * (256L*E + (long)F*K*E + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_conv = emb + 256 * E;
    const float *b_conv = W_conv + (long)F * K * E;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_emb = malloc((size_t)d * E * sizeof(float));
    int L = d - K + 1;
    float *conv_out = malloc((size_t)L * F * sizeof(float));
    float *pooled = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *src = emb + xi[t] * E;
            float *dst = x_emb + t * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int l = 0; l < L; l++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = W_conv + ((long)f * K + kk) * E;
                    const float *e = x_emb + (l + kk) * E;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * w[ee];
                }
                conv_out[l * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int l = 1; l < L; l++) {
                float v = conv_out[l * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear head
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

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```