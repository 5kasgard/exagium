```hypothesis
Family: label-conv1d -- a 1D convolutional network over learned byte embeddings.
Why: Character-level language modeling benefits from local pattern detection (n-grams, morphemes). A small convnet with embeddings captures position-invariant features better than linear models or fixed n-grams, while being faster and smaller than transformers or RNNs.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear (≈15k Ir/item).
```

```python
"""label-conv1d: 1D conv over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256, 64) -> Conv1d(64, 128, k=3, padding=1) -> ReLU -> GlobalMaxPool -> Linear(128, 65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 64
NUM_FILTERS = 128
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k):  # x: (N, L, C) -> (N, L, C*k)
    N, L, C = x.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, (k, C), axis=(1, 2)).reshape(N, L, C * k)
    return cols


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, L = X.shape
    rng = np.random.default_rng(SEED)

    # params
    E = (rng.normal(0, 0.02, (256, EMB_DIM))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL_SIZE)), (NUM_FILTERS, EMB_DIM * KERNEL_SIZE))).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [E, W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            emb = E[xb]  # (B, L, D)
            cols = im2col(emb, KERNEL_SIZE)  # (B, L, D*k)
            conv = cols @ W_conv.T + b_conv  # (B, L, F)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)  # (B, F)
            logits = pool @ W_out + b_out  # (B, C)
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # backward
            grad_W_out = pool.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_out.T
            grad_relu = grad_pool[:, None, :] * (conv > 0)
            grad_W_conv = grad_relu.transpose(0, 2, 1).reshape(-1, NUM_FILTERS).T @ cols.reshape(-1, EMB_DIM * KERNEL_SIZE) / len(yb) + L2 * W_conv
            grad_b_conv = grad_relu.sum(axis=(0, 1))
            grad_cols = grad_relu @ W_conv  # (B, L, D*k)
            # fold back to emb grad
            grad_emb = np.zeros_like(emb)
            pad = KERNEL_SIZE // 2
            for kk in range(KERNEL_SIZE):
                grad_emb[:, :, kk * EMB_DIM:(kk + 1) * EMB_DIM] += grad_cols[:, pad:-pad if pad else None, kk * EMB_DIM:(kk + 1) * EMB_DIM]
            grad_E = np.zeros_like(E)
            np.add.at(grad_E, xb.reshape(-1), grad_emb.reshape(-1, EMB_DIM))
            grads = [grad_E, grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights: magic, L, EMB_DIM, NUM_FILTERS, KERNEL_SIZE, C; then flat floats
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<6i", magic, L, EMB_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    flat = np.concatenate([p.ravel() for p in params]).astype("<f4")
    open(sys.argv[4], "wb").write(header + flat.tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    int L = hd[1], D = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (L != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected arch\n"); return 3; }
    long expect = 24 + 4L * (256L * D + (long)F * D * K + F + (long)F * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *E = (const float *)(hd + 6);
    const float *Wc = E + 256L * D;
    const float *bc = Wc + (long)F * D * K;
    const float *Wo = bc + F;
    const float *bo = Wo + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc((size_t)L * D * sizeof(float));
    float *cols = malloc((size_t)L * D * K * sizeof(float));
    float *conv = malloc((size_t)L * F * sizeof(float));
    float *pool = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));
    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        // embedding lookup
        for (int t = 0; t < L; t++) {
            const float *e = E + (size_t)xi[t] * D;
            memcpy(emb + t * D, e, D * sizeof(float));
        }
        // im2col
        for (int t = 0; t < L; t++) {
            float *col = cols + t * D * K;
            for (int kk = 0; kk < K; kk++) {
                int src = t + kk - pad;
                if (src >= 0 && src < L) memcpy(col + kk * D, emb + src * D, D * sizeof(float));
                else memset(col + kk * D, 0, D * sizeof(float));
            }
        }
        // conv + relu
        for (int t = 0; t < L; t++) {
            const float *col = cols + t * D * K;
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                const float *w = Wc + f * D * K;
                for (int dk = 0; dk < D * K; dk++) sum += col[dk] * w[dk];
                conv[t * F + f] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv[f];
            for (int t = 1; t < L; t++) if (conv[t * F + f] > m) m = conv[t * F + f];
            pool[f] = m;
        }
        // output linear
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wo[f * C + c];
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