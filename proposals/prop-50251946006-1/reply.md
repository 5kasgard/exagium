```hypothesis
Family: label-conv1d. A tiny 1D CNN with per-byte embeddings (E=8), 8 filters of kernel 3, global average pooling, and a 2-class linear head. The 64-sample windows are quantized time series; local convolutions capture spikes, level shifts, and frequency changes that a linear model misses. The model has ~2.3k parameters, so inference is a few hundred FLOPs/item. If dev accuracy does not exceed label-linear by ≥0.5% or if latency exceeds 2× label-linear, the hypothesis fails.
```

```python
"""label-conv1d: 1D CNN with per-byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic(0x434E5631), d, E, F, K, C
  embedding[256*E], conv_w[F*E*K], conv_b[F], linear_w[F*C], linear_b[C]  (all float32)
"""
import json, math, struct, sys

import numpy as np

# hyper-parameters
E = 8          # embedding dimension
F = 8          # number of filters
K = 3          # kernel size (odd, padding=1 to keep length)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # embedding lookup
        h = emb[xb]                     # (B, d, E)
        # conv1d with padding=1 (same length)
        # we implement as im2col for simplicity (small sizes)
        h_pad = np.pad(h, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, E)
        out = np.zeros((B, d, F), np.float32)
        for i in range(d):
            window = h_pad[:, i:i+K, :]          # (B, K, E)
            # (B, K, E) @ (F, E, K)^T -> (B, F)
            out[:, i] = np.einsum('bke,fek->bf', window, conv_w) + conv_b
        h = np.maximum(out, 0)                   # ReLU
        # global average pooling
        h = h.mean(axis=1)                       # (B, F)
        # linear
        logits = h @ lin_w + lin_b               # (B, C)
        return logits, h

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, h = forward(xb)
            g = loss_grad(logits, yb)                    # (B, C)

            # backprop
            # linear
            grad_lin_w = h.T @ g + L2 * lin_w
            grad_lin_b = g.sum(axis=0)
            gh = g @ lin_w.T                             # (B, F)

            # pooling (average)
            gh = gh[:, None, :] / d                      # (B, 1, F) -> broadcast to (B, d, F)

            # ReLU
            gh = gh * (h[:, None, :] > 0)                # but h is (B, F), need (B, d, F)
            # Actually we need the pre-ReLU conv output. We'll recompute or store.
            # For simplicity, recompute conv output in backward pass (small model).
            # Recompute conv output for this batch
            h_emb = emb[xb]                              # (B, d, E)
            h_pad = np.pad(h_emb, ((0,0),(1,1),(0,0)), mode='constant')
            conv_out = np.zeros((B, d, F), np.float32)
            for i in range(d):
                window = h_pad[:, i:i+K, :]
                conv_out[:, i] = np.einsum('bke,fek->bf', window, conv_w) + conv_b
            relu_mask = (conv_out > 0)
            gh = gh * relu_mask

            # conv weights
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = gh.sum(axis=(0,1))
            # input gradient (for embedding)
            grad_emb = np.zeros_like(emb)
            for i in range(d):
                window = h_pad[:, i:i+K, :]              # (B, K, E)
                # grad_conv_w[f, e, k] += sum_b gh[b, i, f] * window[b, k, e]
                grad_conv_w += np.einsum('bf,bke->fek', gh[:, i], window)
                # grad for embedding: for each position in window
                # we need to accumulate into grad_emb[xb[b, i+k-1], e]
                # Since we have padding, indices: i+k-1 from 0 to d-1
                for k_off in range(K):
                    pos = i + k_off - 1
                    if 0 <= pos < d:
                        idx_emb = xb[:, pos]             # (B,)
                        # gh[:, i, f] * conv_w[f, :, k_off] -> (B, E)
                        grad_contrib = np.einsum('bf,fe->be', gh[:, i], conv_w[:, :, k_off])
                        np.add.at(grad_emb, idx_emb, grad_contrib)

            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E5631  # "CNV1"
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<6i", magic, d, E, F, K, C))
        f.write(emb.astype("<f4").tobytes())
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(lin_w.astype("<f4").tobytes())
        f.write(lin_b.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   magic(0x434E5631), d, E, F, K, C (int32 each)
 *   embedding[256*E], conv_w[F*E*K], conv_b[F], lin_w[F*C], lin_b[C] (float32)
 */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 8 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 24 +
        256L*E*4 + F*E*K*4 + F*4 + F*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L*E;
    const float *conv_b = conv_w + F*E*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + xi[j] * E;
            float *dst = h_emb + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // conv1d with padding=1 (same length)
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos = j + kk - 1;
                    if (pos >= 0 && pos < d) {
                        const float *w = conv_w + (f * E * K) + kk * E;
                        const float *h = h_emb + pos * E;
                        for (int e = 0; e < E; e++) sum += h[e] * w[e];
                    }
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h_emb); free(conv_out); free(pooled); free(logits);
    return 0;
}
```