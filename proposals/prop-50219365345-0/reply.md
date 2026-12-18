```hypothesis
Family: label-conv1d (1D convolution + global max-pool + linear).
Why: The anomaly task is temporal; a small 1D CNN captures local spike/shift/frequency patterns that a linear model misses, while staying tiny (≈800 bytes weights, ~2k MACs/item).
Failure signal: dev accuracy ≤ label-linear (≈0.90) or CPU cost ≥ 2× label-linear.
```
```python
"""label-conv1d: 1D conv (K=8, L=5) + ReLU + global max-pool + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x414E4F4D) d K L C  | mu[d] sigma[d]  W1[K*L] b1[K]  W2[K*C] b2[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, L = 8, 5                 # 8 filters, kernel 5
C = 2                       # binary
D = 64                      # input length (from card)
P = D - L + 1               # 60 positions after valid conv

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score (ordinal features)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    mu32 = mu.astype(np.float32)
    sd32 = sd.astype(np.float32)

    # normalized float32 input [n, D]
    Xn = ((X.astype(np.float32) - mu32) / sd32)

    # parameters
    W1 = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b1 = np.zeros(K, np.float32)
    W2 = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # pre-allocate patch matrix [BATCH, P, L]
    patch = np.empty((BATCH, P, L), np.float32)
    conv_out = np.empty((BATCH, P, K), np.float32)
    relu_out = np.empty((BATCH, P, K), np.float32)
    pooled = np.empty((BATCH, K), np.float32)
    logits = np.empty((BATCH, C), np.float32)
    probs = np.empty((BATCH, C), np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bsz = len(idx)
            xb = Xn[idx]                 # [bsz, D]
            yb = y[idx]

            # im2col patches [bsz, P, L]
            for p in range(P):
                patch[:bsz, p, :] = xb[:, p:p+L]

            # forward
            # conv: [bsz, P, L] @ [L, K] -> [bsz, P, K]
            conv_out[:bsz] = patch[:bsz] @ W1.T + b1   # W1.T is [L, K]
            np.maximum(conv_out[:bsz], 0, out=relu_out[:bsz])
            np.max(relu_out[:bsz], axis=1, out=pooled[:bsz])
            logits[:bsz] = pooled[:bsz] @ W2 + b2

            # softmax + cross-entropy gradient
            logits[:bsz] -= logits[:bsz].max(axis=1, keepdims=True)
            np.exp(logits[:bsz], out=probs[:bsz])
            probs[:bsz] /= probs[:bsz].sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs[:bsz] /= bsz

            # backward
            # grad_W2 = pooled.T @ probs  [K, C]
            # grad_b2 = probs.sum(0)       [C]
            grad_W2 = pooled[:bsz].T @ probs[:bsz] + L2 * W2
            grad_b2 = probs[:bsz].sum(axis=0)

            # grad_pooled = probs @ W2.T   [bsz, K]
            grad_pooled = probs[:bsz] @ W2.T

            # max-pool backward: route gradient to max position
            grad_relu = np.zeros((bsz, P, K), np.float32)
            max_pos = np.argmax(relu_out[:bsz], axis=1)  # [bsz, K]
            for k in range(K):
                grad_relu[np.arange(bsz), max_pos[:, k], k] = grad_pooled[:, k]

            # ReLU backward
            grad_conv = grad_relu * (conv_out[:bsz] > 0)

            # conv backward: W1 grad = patch^T @ grad_conv  [L, K] -> transpose to [K, L]
            # b1 grad = sum over batch and pos
            grad_W1 = np.zeros((K, L), np.float32)
            for p in range(P):
                grad_W1 += patch[:bsz, p, :].T @ grad_conv[:, p, :]
            grad_W1 = grad_W1.T + L2 * W1
            grad_b1 = grad_conv.sum(axis=(0, 1))

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x414E4F4D  # 'ANOM'
    hdr = struct.pack("<5i", magic, D, K, L, C)
    body = (mu32.tobytes() + sd32.tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1) per record.
 * Weights layout (little-endian):
 *   int32 magic(0x414E4F4D), d, K, L, C
 *   float32 mu[d], sigma[d], W1[K*L], b1[K], W2[K*C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K != 8 || L != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int P = d - L + 1;                     // 60
    long expected = 20L + 4L * (2L*d + (long)K*L + K + (long)K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sigma = mu + d;
    const float *W1 = sigma + d;
    const float *b1 = W1 + (long)K * L;
    const float *W2 = b1 + K;
    const float *b2 = W2 + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv[60][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sigma[j];

        // conv + ReLU
        for (int p = 0; p < P; p++) {
            for (int f = 0; f < K; f++) {
                float acc = b1[f];
                for (int l = 0; l < L; l++) acc += norm[p + l] * W1[f * L + l];
                conv[p][f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max-pool
        for (int f = 0; f < K; f++) {
            float m = conv[0][f];
            for (int p = 1; p < P; p++) if (conv[p][f] > m) m = conv[p][f];
            pooled[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int f = 0; f < K; f++) acc += pooled[f] * W2[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```