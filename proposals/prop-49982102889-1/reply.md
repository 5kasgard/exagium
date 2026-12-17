```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear).  
Why: The anomaly signal is temporal (spikes, level shifts, frequency changes). A small 1D CNN with a few filters and a kernel size of 5 can detect local patterns that a bag-of-bytes linear model misses. The model is tiny (≈300 params) so inference is fast and training is deterministic.  
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or instructions per item exceed label-linear by >20%.
```

```python
"""label-cnn1d: 1D CNN (embed -> conv1d -> ReLU -> global max pool -> linear) for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: magic 0x434E4E31, d, K, Ks, C; float32 emb[256], W[K][Ks], b[K], W2[K][C], b2[C]."""
import json, math, struct, sys

import numpy as np

K = 8          # number of filters
KS = 5         # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    L = d - KS + 1                     # conv output length
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, 256) * math.sqrt(6.0 / 256)).astype(np.float32)
    W = (rng.uniform(-1, 1, (K, KS)) * math.sqrt(6.0 / KS)).astype(np.float32)
    b = np.zeros(K, np.float32)
    W2 = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # forward
            x_emb = emb[xb]             # (B, d)
            # unfold for conv: (B, L, KS)
            x_unf = np.lib.stride_tricks.sliding_window_view(x_emb, KS, axis=1)
            conv = x_unf @ W.T + b      # (B, L, K)
            relu = np.maximum(conv, 0)
            max_pool = relu.max(axis=1) # (B, K)
            logits = max_pool @ W2 + b2 # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B     # (B, C)

            # backward
            grad_W2 = max_pool.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_max = grad_logits @ W2.T                       # (B, K)

            # max pool backward: only the max position gets gradient
            argmax = relu.argmax(axis=1)                        # (B, K)
            grad_relu = np.zeros_like(relu)
            grad_relu[np.arange(B)[:, None], argmax, np.arange(K)] = grad_max

            # ReLU backward
            grad_conv = grad_relu * (conv > 0)

            # conv backward
            grad_W = np.zeros_like(W)
            grad_b = grad_conv.sum(axis=(0, 1))
            grad_x_unf = np.zeros_like(x_unf)
            for k in range(K):
                grad_W[k] = grad_conv[:, :, k].T @ x_unf[:, :, :]  # (KS,) = (L, B) @ (B, L, KS) -> sum over B,L
                grad_x_unf[:, :, :] += grad_conv[:, :, k, None] * W[k]   # (B, L, KS)
            # fold grad_x_unf back to (B, d)
            grad_x_emb = np.zeros_like(x_emb)
            # each position in x_emb receives gradients from KS windows
            for offset in range(KS):
                grad_x_emb[:, offset:offset+L] += grad_x_unf[:, :, offset]

            # embedding backward
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.ravel())
            # L2 on embedding (optional, small)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W, grad_b, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, K, KS, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], KS = hd[3], C = hd[4];
    int L = d - KS + 1;
    long expected = 20L + 4L * (256L + (long)K * KS + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W   = emb + 256;
    const float *b   = W + (long)K * KS;
    const float *W2  = b + K;
    const float *b2  = W2 + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc(sizeof(float) * L * K);
    float *max_pool = malloc(sizeof(float) * K);
    float *logits   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed
        float x_emb[64];   // d <= 64 per card
        for (int j = 0; j < d; j++) x_emb[j] = emb[xi[j]];

        // conv + ReLU + global max pool
        for (int f = 0; f < K; f++) max_pool[f] = -INFINITY;
        for (int t = 0; t < L; t++) {
            for (int f = 0; f < K; f++) {
                float sum = b[f];
                for (int kk = 0; kk < KS; kk++) sum += x_emb[t + kk] * W[(long)f * KS + kk];
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > max_pool[f]) max_pool[f] = val;
            }
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < K; f++) sum += max_pool[f] * W2[(long)f * C + c];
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