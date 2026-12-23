```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: The anomalies (spikes, level shifts, frequency changes) create distinctive local patterns in the 64-sample sinusoidal windows. A tiny 1D CNN (8 filters of width 3) captures these temporal motifs better than per-position linear models, while global max pooling yields translation-invariant detection. The model has ~200 parameters, trains in seconds, and runs in ~2k cycles/item.  
Failure signal: dev accuracy ≤ label-linear (≈90%) or inference >10k instructions/item.
```

```python
"""label-cnn1d: 1D CNN (8 filters, width 3) + global max pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Weights format:
  magic 0x414E4F4D ("ANOM"), d=64, F=8, K=3, C=2
  float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
F, K, C = 8, 3, 2          # filters, kernel size, classes
D = 64                     # input length (fixed by card)
PAD = K // 2               # same padding
OUT_LEN = D                # after same padding
RNG = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize and compute per-position mean/std on full train set
    X = dequantize(X_bytes)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # init weights
    W_conv = (RNG.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin  = (RNG.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, D)
        B = x.shape[0]
        # conv with same padding (zero pad)
        x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
        # (B, OUT_LEN, K) @ (F, K)^T -> (B, OUT_LEN, F)
        conv = np.zeros((B, OUT_LEN, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv[:, :, f] += x_pad[:, k:k+OUT_LEN] * W_conv[f, k]
        conv += b_conv
        h = np.maximum(conv, 0)  # ReLU
        pool = h.max(axis=1)     # global max pool -> (B, F)
        logits = pool @ W_lin + b_lin  # (B, C)
        return logits, pool, h, conv

    def backward(grad_logits, pool, h, conv, x):
        B = x.shape[0]
        # grad_logits: (B, C)
        grad_W_lin = pool.T @ grad_logits
        grad_b_lin = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ W_lin.T  # (B, F)

        # ReLU backward
        grad_h = np.zeros_like(h)
        grad_h[h > 0] = np.repeat(grad_pool[:, :, None], OUT_LEN, axis=2)[h > 0]

        # conv backward
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        grad_x_pad = np.zeros((B, D + 2*PAD), np.float32)
        x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
        for f in range(F):
            grad_b_conv[f] = grad_h[:, :, f].sum()
            for k in range(K):
                grad_W_conv[f, k] = (grad_h[:, :, f] * x_pad[:, k:k+OUT_LEN]).sum()
                grad_x_pad[:, k:k+OUT_LEN] += grad_h[:, :, f] * W_conv[f, k]
        # remove padding
        grad_x = grad_x_pad[:, PAD:PAD+D]
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin], grad_x

    t = 0
    for epoch in range(EPOCHS):
        order = RNG.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits, pool, h, conv = forward(xb)
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)

            grads, _ = backward(grad_logits, pool, h, conv, xb)
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x414E4F4D, D, F, K, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int PAD = K/2, OUT_LEN = D;
    size_t expected = 20
        + 4L*D*2            // mean, std
        + 4L*F*K            // W_conv
        + 4L*F              // b_conv
        + 4L*F*C            // W_lin
        + 4L*C;             // b_lin
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + D;
    const float *W_conv = std + D;
    const float *b_conv = W_conv + F*K;
    const float *W_lin  = b_conv + F;
    const float *b_lin  = W_lin + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(D * sizeof(float));
    float *x_pad = malloc((D + 2*PAD) * sizeof(float));
    float *conv_out = malloc(OUT_LEN * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // dequantize and normalize
        for (int j = 0; j < D; j++) {
            float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
            x_norm[j] = (val - mean[j]) / std[j];
        }

        // pad
        memset(x_pad, 0, (D + 2*PAD) * sizeof(float));
        memcpy(x_pad + PAD, x_norm, D * sizeof(float));

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f*K;
            float bf = b_conv[f];
            for (int t = 0; t < OUT_LEN; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += x_pad[t + kk] * wf[kk];
                conv_out[t*F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int t = 1; t < OUT_LEN; t++) {
                float v = conv_out[t*F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[f*C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```