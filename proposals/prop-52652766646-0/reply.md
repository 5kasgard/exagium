```hypothesis
Family: label-conv1d — a tiny 1D CNN with weight sharing across the 64 time steps.
Why: The anomalies (spike, level shift, frequency change) are local temporal patterns that a linear per-position model cannot capture efficiently. A 1D convolution with a few filters can learn detectors for derivatives, steps, and period changes, sharing weights across positions.
Failure signal: If dev accuracy does not exceed label-linear by at least 1 percentage point, the added complexity is not justified.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256->E) -> Conv1d(K filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2)
E=8, K=16. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(200, ceil(600000/n)).
Deterministic seed=1. Exports flat float32 weights with magic 0x434E5631."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dim
K = 16         # number of conv filters
KS = 3         # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 200

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]  # 64
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (256, E)
    Emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    # Conv: (K, E, KS)
    W_conv = rng.normal(0, math.sqrt(2.0 / (E * KS)), (K, E, KS)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Linear: (C, K)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), (C, K)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [Emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    pad = KS // 2

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]           # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            emb = Emb[x]         # fancy indexing works
            # Conv1d with padding=1: output (B, d, K)
            conv_out = np.zeros((B, d, K), np.float32)
            for k in range(K):
                for i in range(KS):
                    # weight slice: (E,)
                    w = W_conv[k, :, i]
                    # input slice: (B, E) at position offset
                    pos = np.arange(d) + i - pad
                    pos = np.clip(pos, 0, d-1)
                    inp = emb[np.arange(B)[:, None], pos]  # (B, d, E)
                    conv_out[:, :, k] += inp @ w
            conv_out += b_conv
            h = np.maximum(conv_out, 0)  # ReLU
            # Global max pool over time: (B, K)
            pooled = h.max(axis=1)
            logits = pooled @ W_lin.T + b_lin  # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yy)  # (B, C)

            # Backprop
            grad_W_lin = grad_logits.T @ pooled + L2 * W_lin      # (C, K)
            grad_b_lin = grad_logits.sum(axis=0)                  # (C,)
            grad_pooled = grad_logits @ W_lin                     # (B, K)

            # Through max pool: gradient only to max positions
            grad_h = np.zeros_like(h)
            max_pos = h.argmax(axis=1)  # (B, K)
            for b in range(B):
                for k in range(K):
                    grad_h[b, max_pos[b, k], k] = grad_pooled[b, k]

            # Through ReLU
            grad_conv = grad_h * (conv_out > 0)

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0,1))  # (K,)
            grad_emb = np.zeros_like(emb)

            for k in range(K):
                for i in range(KS):
                    w = W_conv[k, :, i]
                    pos = np.arange(d) + i - pad
                    pos = np.clip(pos, 0, d-1)
                    inp = emb[np.arange(B)[:, None], pos]  # (B, d, E)
                    g = grad_conv[:, :, k:k+1]  # (B, d, 1)
                    grad_W_conv[k, :, i] += (inp * g).sum(axis=(0,1)) + L2 * w
                    # gradient wrt input embedding
                    grad_emb[np.arange(B)[:, None], pos] += g * w

            # Embedding gradient: accumulate over positions
            grad_Emb = np.zeros_like(Emb)
            np.add.at(grad_Emb, x, grad_emb)
            grad_Emb += L2 * Emb

            grads = [grad_Emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, K, KS, C
    # Order: Emb(256*E), W_conv(K*E*KS), b_conv(K), W_lin(C*K), b_lin(C)
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<6i", magic, d, E, K, KS, C)
    blob = header
    blob += Emb.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1).
 * Weights format: magic(0x434E5631), d, E, K, KS, C (6 int32),
 * then float32 arrays: Emb[256*E], W_conv[K*E*KS], b_conv[K], W_lin[C*K], b_lin[C]. */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], KS = hd[4], C = hd[5];
    if (d != 64 || E != 8 || K != 16 || KS != 3 || C != 2) {
        fprintf(stderr, "unexpected dims: d=%d E=%d K=%d KS=%d C=%d\n", d, E, K, KS, C);
        return 3;
    }
    long expected = 24L + 4L * (256L * E + (long)K * E * KS + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 6);
    const float *Emb = ptr; ptr += 256 * E;
    const float *W_conv = ptr; ptr += K * E * KS;
    const float *b_conv = ptr; ptr += K;
    const float *W_lin = ptr; ptr += C * K;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = Emb + xi[t] * E;
            memcpy(emb + t * E, e, E * sizeof(float));
        }

        // Conv1d with padding=1 (KS=3, pad=1)
        for (int t = 0; t < d; t++) {
            for (int kk = 0; kk < K; kk++) {
                float sum = b_conv[kk];
                for (int ki = 0; ki < KS; ki++) {
                    int pos_in = t + ki - 1;
                    if (pos_in < 0) pos_in = 0;
                    else if (pos_in >= d) pos_in = d - 1;
                    const float *w = W_conv + (kk * E * KS + ki * E);
                    const float *in = emb + pos_in * E;
                    for (int ee = 0; ee < E; ee++) sum += in[ee] * w[ee];
                }
                conv_out[t * K + kk] = sum;
            }
        }

        // ReLU + Global Max Pool
        for (int kk = 0; kk < K; kk++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * K + kk];
                if (v > mx) mx = v;
            }
            pooled[kk] = mx > 0 ? mx : 0; // ReLU after max? Actually ReLU before max.
            // Wait: we need ReLU then max. But max of ReLU is same as ReLU of max if we do ReLU first.
            // Let's do ReLU then max: we can just do max over ReLU(conv_out).
        }
        // Actually we need ReLU before max. Let's recompute:
        for (int kk = 0; kk < K; kk++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * K + kk];
                if (v < 0) v = 0;
                if (v > mx) mx = v;
            }
            pooled[kk] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int kk = 0; kk < K; kk++) sum += pooled[kk] * W_lin[c * K + kk];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```