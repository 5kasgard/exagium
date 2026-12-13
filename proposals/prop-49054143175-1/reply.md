```hypothesis
Family: label-cnn, a shallow 1D convolutional network with character embeddings.
Why: CNNs capture local n-gram statistics with parameter sharing across positions, learning distributed representations that generalize better than fixed n-grams on small data. The inductive bias of locality and translation invariance suits character-level language modeling.
Falsification: If dev accuracy < 0.5157 (Kneser-Ney) or inference cost (Ir/item) exceeds label-kn's cost, the hypothesis fails.
```

```python
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 32          # embedding dimension
F = 64          # number of convolutional filters
K = 3           # kernel size (odd)
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-5       # weight decay

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = rng.normal(0, 0.01, size=(256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0/(K*E)), size=(F, K*E)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0/F), size=(F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        B = X_batch.shape[0]
        emb_seq = emb[X_batch]  # (B, d, E)
        pad = np.zeros((B, d+2, E), dtype=np.float32)
        pad[:, 1:-1, :] = emb_seq
        conv_in = np.lib.stride_tricks.sliding_window_view(pad, (K, E), axis=(1,2))
        conv_in = conv_in.squeeze(2).reshape(B, d, K*E)
        conv_out = np.matmul(conv_in, conv_w.T) + conv_b
        relu_out = np.maximum(conv_out, 0)
        pooled = relu_out.mean(axis=1)
        logits = np.matmul(pooled, lin_w) + lin_b
        return logits, pooled, relu_out, conv_in, emb_seq, pad

    def backward(grad_logits, pooled, relu_out, conv_in, emb_seq, pad, X_batch):
        B = X_batch.shape[0]
        grad_lin_w = np.matmul(pooled.T, grad_logits)
        grad_lin_b = grad_logits.sum(axis=0)
        grad_pooled = np.matmul(grad_logits, lin_w.T)
        grad_relu = grad_pooled[:, None, :] / d
        grad_conv = grad_relu * (relu_out > 0)
        grad_conv_w = np.matmul(grad_conv.reshape(-1, F).T, conv_in.reshape(-1, K*E))
        grad_conv_b = grad_conv.sum(axis=(0,1))
        grad_conv_in = np.matmul(grad_conv, conv_w)
        grad_pad = np.zeros((B, d+2, E), dtype=np.float32)
        grad_conv_in_reshaped = grad_conv_in.reshape(B, d, K, E)
        for k in range(K):
            grad_pad[:, k:k+d, :] += grad_conv_in_reshaped[:, :, k, :]
        grad_emb_seq = grad_pad[:, 1:-1, :]
        grad_emb = np.zeros_like(emb)
        np.add.at(grad_emb, X_batch, grad_emb_seq)
        return grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            logits, pooled, relu_out, conv_in, emb_seq, pad = forward(X_batch)
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits /= len(y_batch)
            grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b = backward(
                grad_logits, pooled, relu_out, conv_in, emb_seq, pad, X_batch)
            grad_emb += L2 * emb
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w
            t += 1
            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<6i", magic, d, E, F, K, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + (long)F * K * E + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pad = malloc((d + 2) * E * sizeof(float));
    float *pool_sum = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(pad, 0, (d + 2) * E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + (size_t)xi[j] * E;
            memcpy(pad + (j + 1) * E, e, E * sizeof(float));
        }

        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((size_t)f * K + kk) * E;
                    const float *p = pad + (j + kk) * E;
                    for (int e = 0; e < E; e++) {
                        sum += p[e] * w[e];
                    }
                }
                if (sum > 0.0f) pool_sum[f] += sum;
            }
        }

        for (int f = 0; f < F; f++) pool_sum[f] /= d;

        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_sum[f] * lin_w[(size_t)f * C + c];
            }
            scores[c] = sum;
        }

        best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(pad); free(pool_sum); free(scores);
    return 0;
}
```