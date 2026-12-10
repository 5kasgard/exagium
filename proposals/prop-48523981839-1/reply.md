```hypothesis
Family: label-cnn (character-level CNN with shared embeddings, 1D convolution, global max pooling, linear output).
Why: The 16-byte context is a short character sequence. A CNN with shared embeddings captures local n-gram patterns (like an n-gram model) but generalizes across positions and similar characters via distributed representations, unlike position-specific linear models or fixed-order n-grams. The model is tiny (≈20k parameters), so training is fast and inference is a few 10k FLOPs/item.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared embedding (256 x E) -> 1D conv (kernel=3, F filters, padding=1) -> ReLU -> global max pool -> linear (C classes).
Training: Adam, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Exported weights: magic 0x434E4E31, d=16, E=32, F=64, C=65; then float32 arrays in order:
  emb[256*E], conv_w[F*3*E], conv_b[F], fc_w[C*F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding size
F = 64          # number of filters
K = 3           # kernel size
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He initialization for embeddings and conv, Xavier for fc
    emb = (rng.normal(0, math.sqrt(2.0 / E), (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # forward
            # embedding lookup: (B, d, E)
            e = emb[xb]                 # (B, d, E)
            # conv1d with padding=1: output (B, d, F)
            pad = np.zeros((B, d + 2, E), np.float32)
            pad[:, 1:-1] = e
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += pad[:, k:k+d] @ conv_w[f, k].T
                conv_out[:, :, f] += conv_b[f]
            h = np.maximum(conv_out, 0)     # ReLU
            # global max pool over d positions -> (B, F)
            pooled = h.max(axis=1)
            # linear
            logits = pooled @ fc_w.T + fc_b   # (B, C)

            # softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B           # (B, C)

            # backward
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w   # (C, F)
            grad_fc_b = grad_logits.sum(axis=0)              # (C,)
            grad_pooled = grad_logits @ fc_w                 # (B, F)

            # max pool backward: only max positions get gradient
            # find max indices per batch per filter
            max_idx = h.argmax(axis=1)           # (B, F)
            grad_h = np.zeros_like(h)
            for b in range(B):
                grad_h[b, max_idx[b], np.arange(F)] = grad_pooled[b]

            # ReLU backward
            grad_conv = grad_h * (conv_out > 0)

            # conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))   # (F,)
            # pad gradient for input
            grad_pad = np.zeros_like(pad)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = pad[:, k:k+d].T @ grad_conv[:, :, f]
                    grad_pad[:, k:k+d] += grad_conv[:, :, f] @ conv_w[f, k]
            grad_e = grad_pad[:, 1:-1]                # (B, d, E)

            # embedding backward: scatter-add
            grad_emb = np.zeros_like(emb)
            for b in range(B):
                for j in range(d):
                    grad_emb[xb[b, j]] += grad_e[b, j]
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x434E4E31, d, E, F, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weight format: int32 magic=0x434E4E31, d, E, F, C; then float32 arrays:
 *   emb[256*E], conv_w[F*K*E] (K=3), conv_b[F], fc_w[C*F], fc_b[C] */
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
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4];
    const int K = 3;
    long expected = 20L + 4L * ((long)256 * E + (long)F * K * E + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *e = malloc((size_t)d * E * sizeof(float));      // embedded sequence
    float *conv_out = malloc((size_t)d * F * sizeof(float));
    float *pooled = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + (size_t)xi[j] * E;
            float *dst = e + (size_t)j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + (size_t)f * K * E;
            float bf = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    if (idx >= 0 && idx < d) {
                        const float *ej = e + (size_t)idx * E;
                        const float *w = wf + (size_t)kk * E;
                        for (int v = 0; v < E; v++) sum += ej[v] * w[v];
                    }
                }
                conv_out[(size_t)j * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU fused
            }
        }

        // global max pool over d positions
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int j = 1; j < d; j++) {
                float v = conv_out[(size_t)j * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + (size_t)c * F;
            for (int f = 0; f < F; f++) sum += pooled[f] * w[f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(e); free(conv_out); free(pooled); free(logits);
    return 0;
}
```