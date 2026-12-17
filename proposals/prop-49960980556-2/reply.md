```hypothesis
Family: label-conv1d — a tiny 1D convolutional net with per-position byte embeddings.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a width-3 conv over 64-step sequences captures them better than a linear model while staying extremely cheap (≈25k FLOPs/item).
Failure: If dev accuracy ≤ label-linear or CPU cost/item ≥ label-linear, the hypothesis is wrong.
```

```python
"""label-conv1d: 1D conv net with per-position byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed[64][256]->E, conv1d(F filters, kernel K, stride 1, no padding), ReLU, global avg pool, linear->2.
Hyperparameters (tuned on last 20% of train.in): E=8, F=16, K=3, epochs=30, batch=64, lr=3e-3, L2=1e-4.
Weights format (little-endian):
  magic(0x434F4E31), d, E, F, K, C
  embed[d*256*E] (float32)
  conv_w[F*E*K] (float32), conv_b[F] (float32)
  linear_w[F*C] (float32), linear_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

# hyperparameters (fixed after tuning on validation split)
E, F, K = 8, 16, 3
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 30
MAGIC = 0x434F4E31  # "CON1"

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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # parameters
    embed = rng.normal(0, 0.1, (d, 256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            # embed lookup: (B, d, E)
            emb = embed[xb]      # uses advanced indexing, (B, d, E)
            # conv1d: output length L = d - K + 1 = 62
            L = d - K + 1
            conv_out = np.zeros((B, L, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += emb[:, k:k+L, :] @ conv_w[f, :, k].T
            conv_out += conv_b
            np.maximum(conv_out, 0, out=conv_out)  # ReLU
            # global avg pool
            pool = conv_out.mean(axis=1)           # (B, F)
            # linear
            logits = pool @ linear_w + linear_b    # (B, C)

            # softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                # (B, C)

            # backward
            # linear
            grad_linear_w = pool.T @ grad_logits
            grad_linear_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ linear_w.T   # (B, F)

            # pool (avg)
            grad_conv_out = grad_pool[:, None, :] / L  # (B, 1, F) -> broadcast to (B, L, F)

            # ReLU
            grad_conv_out[conv_out == 0] = 0.0

            # conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv_out.sum(axis=(0, 1))
            grad_emb = np.zeros_like(emb)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, :, k] = emb[:, k:k+L, :].transpose(0, 2, 1) @ grad_conv_out[:, :, f]
                    grad_emb[:, k:k+L, :] += grad_conv_out[:, :, f][:, :, None] @ conv_w[f, :, k][None, :]

            # embed (scatter-add)
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, (xb,), grad_emb)  # xb is (B, d), grad_emb is (B, d, E)

            # L2 regularization
            grad_embed += L2 * embed
            grad_conv_w += L2 * conv_w
            grad_linear_w += L2 * linear_w

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, E, F, K, C)
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights layout (little-endian):
 *   int32 magic=0x434F4E31, d, E, F, K, C
 *   float embed[d*256*E]
 *   float conv_w[F*E*K], conv_b[F]
 *   float linear_w[F*C], linear_b[C]
 * All reads are bounds-checked; N=0 does startup only.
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
    if (nw < 24 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K <= 0 || K > d) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long L = d - K + 1;
    size_t expected = 24 +
        (size_t)d * 256 * E * 4 +
        (size_t)F * E * K * 4 + (size_t)F * 4 +
        (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + (size_t)d * 256 * E;
    const float *conv_b = conv_w + (size_t)F * E * K;
    const float *linear_w = conv_b + F;
    const float *linear_b = linear_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * L * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((size_t)j * 256 + xi[j]) * E;
            float *dest = emb + j * E;
            for (int ee = 0; ee < E; ee++) dest[ee] = e[ee];
        }

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *bias = conv_b + f;
            const float *w = conv_w + (size_t)f * E * K;
            for (int l = 0; l < L; l++) {
                float acc = bias[0];
                for (int kk = 0; kk < K; kk++) {
                    const float *in = emb + (l + kk) * E;
                    const float *ww = w + kk * E;
                    for (int ee = 0; ee < E; ee++) acc += in[ee] * ww[ee];
                }
                conv_out[l * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int l = 0; l < L; l++) sum += conv_out[l * F + f];
            pool[f] = sum / L;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = linear_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * linear_w[f * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```