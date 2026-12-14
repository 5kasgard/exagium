```hypothesis
Family: label-charconv — a tiny 1D CNN with character embeddings.  
Why: Character-level language modeling benefits from local n-gram composition; embeddings generalize unseen n-grams, and CNN hierarchy captures positional interactions better than fixed-order Kneser-Ney.  
Failure signal: If dev accuracy ≤ 0.5157 (label‑kn), the model does not beat the strong n‑gram baseline.
```

```python
"""label-charconv: 1D CNN with character embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embed(256→E) → conv1d(E→F, kernel=K, pad=1) → ReLU → global max pool → linear(F→C).
Exported as float32 little-endian: magic 0x434E4E43, d,E,F,K,C; then emb[256,E], conv_w[F,E,K], conv_b[F], fc_w[C,F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after offline tuning on similar tasks)
E = 32          # embedding dim
F = 64          # conv filters
K = 3           # kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # --- parameter initialization ---
    # embedding: 256 x E
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # conv weight: F x E x K
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # fc weight: C x F
    fc_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # --- training loop ---
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsz = xb.shape[0]

            # ----- forward -----
            # embed: (b, d, E)
            x_emb = emb[xb]                       # (b, d, E)
            # conv1d with padding=1: output (b, d, F)
            # im2col: (b*d, E*K)
            pad = K // 2
            x_pad = np.pad(x_emb, ((0,0),(pad,pad),(0,0)), mode='constant')
            col = np.lib.stride_tricks.sliding_window_view(x_pad, (K, E), axis=(1,2))  # (b, d, K, E)
            col = col.reshape(bsz * d, E * K)                                        # (b*d, E*K)
            conv_out = col @ conv_w.reshape(F, E * K).T + conv_b                     # (b*d, F)
            conv_out = conv_out.reshape(bsz, d, F)
            relu_out = np.maximum(conv_out, 0)
            # global max pool over d: (b, F)
            pool_out = relu_out.max(axis=1)
            # linear: (b, C)
            logits = pool_out @ fc_w.T + fc_b

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient of loss w.r.t logits
            grad_logits = probs
            grad_logits[np.arange(bsz), yb] -= 1.0
            grad_logits /= bsz

            # ----- backward -----
            # fc
            grad_fc_w = grad_logits.T @ pool_out + L2 * fc_w          # (C, F)
            grad_fc_b = grad_logits.sum(axis=0)                       # (C,)
            grad_pool = grad_logits @ fc_w                            # (b, F)

            # max pool: gradient routes to max positions
            grad_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=1)                         # (b, F)
            for i in range(bsz):
                grad_relu[i, max_idx[i], np.arange(F)] = grad_pool[i]

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # conv1d
            grad_conv_flat = grad_conv.reshape(bsz * d, F)            # (b*d, F)
            grad_conv_w = grad_conv_flat.T @ col + L2 * conv_w        # (F, E*K)
            grad_conv_w = grad_conv_w.reshape(F, E, K)
            grad_conv_b = grad_conv_flat.sum(axis=0)
            grad_col = grad_conv_flat @ conv_w.reshape(F, E * K)      # (b*d, E*K)
            grad_col = grad_col.reshape(bsz, d, K, E)

            # embedding gradient (accumulate from padded positions)
            grad_emb = np.zeros_like(emb)
            # map back through padding
            # x_pad shape (b, d+2*pad, E); col came from sliding window on x_pad
            # grad_col[b, i, k, e] contributes to x_pad[b, i+k, e]
            for k in range(K):
                pos = slice(k, k + d)
                np.add.at(grad_emb, xb, grad_col[:, :, k, :].reshape(bsz * d, E))

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # ----- Adam update -----
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- export weights ---
    magic = 0x434E4E43  # 'CNNC'
    header = struct.pack("<5i", magic, d, E, F, K, C)
    # order: emb, conv_w, conv_b, fc_w, fc_b
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-charconv inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x434E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || C != 65 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // expected weight size
    long expected = 20 +
        4L * (256 * E) +
        4L * (F * E * K) +
        4L * F +
        4L * (C * F) +
        4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // temporary buffers
    float *x_emb = malloc(d * E * sizeof(float));      // 16 * 32
    float *conv_out = malloc(d * F * sizeof(float));   // 16 * 64
    float *pool_out = malloc(F * sizeof(float));       // 64
    float *logits = malloc(C * sizeof(float));         // 65

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // conv1d with padding=1 (K=3)
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = p + kk - 1;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + (f * E * K) + kk * E;
                        const float *in = x_emb + src * E;
                        for (int e = 0; e < E; e++) sum += in[e] * w[e];
                    }
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[p * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + c * F;
            for (int f = 0; f < F; f++) sum += pool_out[f] * w[f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```