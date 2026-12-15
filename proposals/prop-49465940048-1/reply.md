```hypothesis
A tiny 1D CNN (label-cnn1) with one convolutional layer over learned byte embeddings captures local n-gram
patterns hierarchically and is far cheaper than Kneser-Ney. With 64 channels, kernel 3, and global max-pooling
it should exceed 0.5157 dev accuracy. If it fails to beat Kneser-Ney, the task needs longer-range memory
or more capacity than a single local layer provides.
```

```python
"""label-cnn1: 1-layer 1D CNN over byte embeddings with global max-pool.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (fixed, no tuning split used)
D_MODEL = 64          # embedding / channel size
KERNEL = 3            # convolution kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
SEED = 1
MAX_EPOCHS = 20
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel):
    """x: (B, L, C) -> (B, L, C*kernel) with zero padding."""
    B, L, C = x.shape
    pad = kernel // 2
    xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, (kernel, C), axis=(1,2))
    # cols shape: (B, L, 1, kernel, C) -> (B, L, kernel*C)
    return cols.reshape(B, L, -1)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, L = X_bytes.shape
    assert L == 16

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.02, (256, D_MODEL))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0/(D_MODEL*KERNEL)), (D_MODEL, D_MODEL*KERNEL))).astype(np.float32)
    b_conv = np.zeros(D_MODEL, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0/D_MODEL), (D_MODEL, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / N))):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, L)
            yb = y[idx]                # (B,)

            # Forward
            x_emb = emb[xb]            # (B, L, D)
            col = im2col(x_emb, KERNEL) # (B, L, D*K)
            conv = col @ W_conv.T + b_conv   # (B, L, D)
            h = np.maximum(conv, 0)    # ReLU
            pool = h.max(axis=1)       # (B, D)
            logits = pool @ W_out + b_out  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)           # (B, C)

            # Backward
            grad_W_out = pool.T @ probs + L2 * W_out
            grad_b_out = probs.sum(axis=0)

            grad_pool = probs @ W_out.T                # (B, D)
            grad_h = grad_pool * (h > 0)               # (B, L, D) via broadcasting? pool gradient goes to max positions only.
            # Need gradient w.r.t h before max-pool: route gradient to max positions
            max_mask = (h == h.max(axis=1, keepdims=True))
            # If multiple max, split equally? Use first (deterministic). We'll use mask / count.
            count = max_mask.sum(axis=1, keepdims=True)
            grad_h = max_mask * (grad_pool[:, None, :] / count)  # (B, L, D)

            grad_conv = grad_h
            grad_W_conv = col.transpose(0,2,1).reshape(-1, D_MODEL*KERNEL).T @ grad_conv.reshape(-1, D_MODEL)
            grad_W_conv = grad_W_conv.T + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0,1))

            grad_col = grad_conv @ W_conv                # (B, L, D*K)
            # gradient w.r.t x_emb: col2im
            grad_x_emb = np.zeros_like(x_emb)
            pad = KERNEL // 2
            for k in range(KERNEL):
                grad_x_emb[:, k:k+L, :] += grad_col[:, :, k*D_MODEL:(k+1)*D_MODEL]

            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.ravel())

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, L, D, K, C, then arrays
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, L, D_MODEL, KERNEL, C)
    body = (emb.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_out.astype("<f4").tobytes() +
            b_out.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int L = hd[1], D = hd[2], K = hd[3], C = hd[4];
    if (L != 16 || K != 3 || D != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(256*D + D*D*K + D + D*C + C)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(wbuf + 20);
    const float *W_conv = emb + 256*D;
    const float *b_conv = W_conv + D*D*K;
    const float *W_out = b_conv + D;
    const float *b_out = W_out + D*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(L * D * sizeof(float));
    float *conv = malloc(L * D * sizeof(float));
    float *pool = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)L) { fprintf(stderr, "item %ld len %u != %d\n", i, k, L); return 3; }

        // Embedding lookup
        for (int t = 0; t < L; t++) {
            const float *e = emb + xi[t] * D;
            memcpy(x_emb + t*D, e, D*sizeof(float));
        }

        // Conv1D with padding=1, kernel=3, ReLU
        int pad = K/2;
        for (int t = 0; t < L; t++) {
            for (int c = 0; c < D; c++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - pad;
                    if (src >= 0 && src < L) {
                        const float *w = W_conv + c*(D*K) + kk*D;
                        const float *xe = x_emb + src*D;
                        for (int d = 0; d < D; d++) sum += xe[d] * w[d];
                    }
                }
                conv[t*D + c] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int c = 0; c < D; c++) {
            float m = conv[c];
            for (int t = 1; t < L; t++) if (conv[t*D + c] > m) m = conv[t*D + c];
            pool[c] = m;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int d = 0; d < D; d++) sum += pool[d] * W_out[d*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```