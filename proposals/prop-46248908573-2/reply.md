```hypothesis
Propose a small 1D CNN with shared byte embeddings (family "label-cnn"). The model learns a 32-dim embedding per byte, applies a kernel-3 convolution with 32 filters and ReLU, global max-pooling, then a linear layer to 65 classes. This captures local n-gram patterns (crucial for character-level language modeling) while staying tiny (~13k params). It should beat the linear model (0.3375) because the linear model cannot model interactions between adjacent bytes. If dev accuracy does not exceed 0.34, the hypothesis that local patterns help is false for this context length.
```
```python
"""label-cnn: 1D CNN with shared byte embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed 256->32, conv1d(k=3, filters=32, ReLU), global max pool, linear->65.
Adam lr=1e-3, batch=64, epochs=ceil(600000/n), L2=1e-5.
Weights format (little-endian): magic 0x434E4E31, d,D,K,F,C; float32 E[256,D], W_conv[F,K,D], b_conv[F], W_out[C,F], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
D = 32          # embedding dim
K = 3           # kernel size
F = 32          # filters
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]          # 16
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    E = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * D)), (F, K, D))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [E, W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute one-hot indices for embedding lookup? We'll just gather.
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_bytes[idx]          # (B, d)
            yy = y[idx]               # (B,)
            B = x.shape[0]

            # Forward
            # Embedding: (B, d, D)
            emb = E[x]                # (B, d, D)
            # Conv1D valid: output length L = d - K + 1
            L = d - K + 1
            conv_out = np.zeros((B, L, F), np.float32)
            for f in range(F):
                for p in range(K):
                    conv_out[:, :, f] += emb[:, p:p+L, :] @ W_conv[f, p].T
            conv_out += b_conv
            h = np.maximum(conv_out, 0)   # ReLU
            # Global max pool over time
            pool = h.max(axis=1)           # (B, F)
            logits = pool @ W_out.T + b_out   # (B, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # Backprop
            grad_pool = grad_logits @ W_out.astype(np.float32)        # (B, F)
            grad_W_out = grad_logits.T @ pool                         # (C, F)
            grad_b_out = grad_logits.sum(axis=0)                      # (C,)

            # ReLU grad
            grad_h = np.zeros_like(h)
            # For each position, if h>0 then grad passes
            mask = (h > 0).astype(np.float32)
            for i in range(L):
                grad_h[:, i, :] = grad_pool * mask[:, i, :]

            # Conv grad
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            grad_emb = np.zeros_like(emb)
            for f in range(F):
                grad_b_conv[f] = grad_h[:, :, f].sum(axis=0)
                for p in range(K):
                    # grad_W_conv[f, p] = grad_h[:, :, f].T @ emb[:, p:p+L, :]  (D, D) but we need (D,) per filter? Actually W_conv[f,p] is (D,), so grad is sum over batch and positions of grad_h * emb
                    # grad_W_conv[f, p] = (grad_h[:, :, f].T @ emb[:, p:p+L, :]).sum(axis=0)? Let's do correctly:
                    # conv_out[b, i, f] = sum_p emb[b, i+p] @ W_conv[f, p]
                    # So dL/dW_conv[f, p] = sum_b,i dL/dconv_out[b,i,f] * emb[b, i+p]
                    # dL/dconv_out = grad_h (since ReLU grad already applied)
                    grad_W_conv[f, p] = np.sum(grad_h[:, :, f:f+1] * emb[:, p:p+L, :], axis=(0,1))
                    # dL/demb[b, i+p] += dL/dconv_out[b,i,f] * W_conv[f, p]
                    grad_emb[:, p:p+L, :] += grad_h[:, :, f:f+1] * W_conv[f, p]

            # Embedding grad: accumulate from grad_emb
            grad_E = np.zeros_like(E)
            # x indices: (B, d)
            for b in range(B):
                for j in range(d):
                    grad_E[x[b, j]] += grad_emb[b, j]
            # L2 regularization on all weights except biases
            grad_E += L2 * E
            grad_W_conv += L2 * W_conv
            grad_W_out += L2 * W_out

            grads = [grad_E, grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]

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
    # Flatten in order: E (256*D), W_conv (F*K*D), b_conv (F), W_out (C*F), b_out (C)
    flat = np.concatenate([
        E.ravel(),
        W_conv.ravel(),
        b_conv.ravel(),
        W_out.ravel(),
        b_out.ravel()
    ]).astype('<f4')
    header = struct.pack("<5i", MAGIC, d, D, K, F, C)  # wait, 5 ints? Actually we need d,D,K,F,C -> 5 ints
    # But we packed 5 ints with 5i, but we have 6 values? Let's check: MAGIC, d, D, K, F, C -> 6 ints.
    # Fix:
    header = struct.pack("<6i", MAGIC, d, D, K, F, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(flat.tobytes())

if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format (little-endian): int32 magic=0x434E4E31, d,D,K,F,C; float32 E[256*D], W_conv[F*K*D], b_conv[F], W_out[C*F], b_out[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 16 || D != 32 || K != 3 || F != 32 || C != 65) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    long expected = 24 + 4L * (256 * D + F * K * D + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E = p; p += 256 * D;
    const float *W_conv = p; p += F * K * D;
    const float *b_conv = p; p += F;
    const float *W_out = p; p += C * F;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(d * D * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int L = d - K + 1;  // 14

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = E + xi[j] * D;
            memcpy(emb + j * D, e, D * sizeof(float));
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K * D;
            float bf = b_conv[f];
            for (int t = 0; t < L; t++) {
                float sum = bf;
                for (int p = 0; p < K; p++) {
                    const float *wp = wf + p * D;
                    const float *in = emb + (t + p) * D;
                    for (int dd = 0; dd < D; dd++) sum += in[dd] * wp[dd];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f];
            for (int t = 1; t < L; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            const float *wc = W_out + c * F;
            for (int f = 0; f < F; f++) sum += pool[f] * wc[f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```