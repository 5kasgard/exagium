```hypothesis
Factorized Interaction Model (FIM): learns per-feature-value embeddings (K=8), computes bi-interaction pooling
0.5*((sum v)^2 - sum v^2) to capture pairwise interactions, then a tiny ReLU MLP (H=16) for non-linear
combination. Uses the same per-byte lookup table trick as label-linear for O(d*K) inference. Expects to
match label-gbdt accuracy (0.866+) at near label-linear speed (~1000 Ir/item). Fails if interactions
are not predictive or bi-interaction pooling loses critical higher-order structure.
```
```python
"""Factorized Interaction Model (FIM) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-feature-value embeddings (K=8), bi-interaction pooling, 1-hidden ReLU MLP (H=16).
Exported as lookup tables: magic 0x46494D31, d, K, H, C; float32 E[d][256][K], W1[2K][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

K, H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 8, 16, 1, 3e-3, 1e-4, 64, 600000, 100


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
    rng = np.random.default_rng(SEED)

    # Embeddings per feature per value: E[j][v] in R^K
    E = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # MLP on top of [sum_emb, bi_interaction] (2K -> H -> C)
    W1 = (rng.uniform(-1, 1, (2*K, H)) * math.sqrt(6.0 / (2*K))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Gather embeddings: (bs, d, K)
            emb = E[xb]  # (bs, d, K)

            # Sum embeddings: (bs, K)
            sum_emb = emb.sum(axis=1)
            sum_emb_sq = (emb * emb).sum(axis=1)
            bi = 0.5 * (sum_emb * sum_emb - sum_emb_sq)  # (bs, K)

            # Concat: (bs, 2K)
            feat = np.concatenate([sum_emb, bi], axis=1)

            # MLP forward
            h = feat @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)

            # Backprop
            grad_h_relu = grad_logits @ W2.T  # (bs, H)
            grad_h = grad_h_relu * (h > 0).astype(np.float32)  # (bs, H)

            grad_W2 = h_relu.T @ grad_logits + L2 * W2  # (H, C)
            grad_b2 = grad_logits.sum(axis=0)             # (C,)
            grad_W1 = feat.T @ grad_h + L2 * W1           # (2K, H)
            grad_b1 = grad_h.sum(axis=0)                  # (H,)

            # Gradient w.r.t feat: (bs, 2K)
            grad_feat = grad_h @ W1.T

            # Split grad_feat to sum_emb and bi
            grad_sum_emb = grad_feat[:, :K]  # (bs, K)
            grad_bi = grad_feat[:, K:]       # (bs, K)

            # bi = 0.5*(sum_emb^2 - sum_emb_sq)
            # d bi / d sum_emb = sum_emb
            # d bi / d sum_emb_sq = -0.5
            grad_sum_emb += grad_bi * sum_emb
            grad_sum_emb_sq = -0.5 * grad_bi

            # sum_emb = emb.sum(axis=1) => grad_emb += grad_sum_emb[:, None, :]
            # sum_emb_sq = (emb^2).sum(axis=1) => grad_emb += 2*emb * grad_sum_emb_sq[:, None, :]
            grad_emb = grad_sum_emb[:, None, :] + 2.0 * emb * grad_sum_emb_sq[:, None, :]  # (bs, d, K)

            # Accumulate grad_E
            grad_E = np.zeros_like(E)
            np.add.at(grad_E, xb, grad_emb)
            grad_E += L2 * E

            grads = [grad_E, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic, d, K, H, C
    out = struct.pack("<5i", 0x46494D31, d, K, H, C)
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorized Interaction Model (FIM) inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 20 || hd[0] != 0x46494D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d < 1 || d > 256 || K < 1 || K > 64 || H < 0 || H > 256 || C < 1 || C > 256) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    long expected = 20L + 4L * d * 256 * K + 4L * (2L * K * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (long)d * 256 * K;
    const float *b1 = W1 + (long)2 * K * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(K, sizeof(float));
    float *sum_emb_sq = calloc(K, sizeof(float));
    float *feat = malloc(2 * K * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(sum_emb, 0, K * sizeof(float));
        memset(sum_emb_sq, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * K;
            for (int f = 0; f < K; f++) {
                float v = e[f];
                sum_emb[f] += v;
                sum_emb_sq[f] += v * v;
            }
        }

        for (int f = 0; f < K; f++) {
            feat[f] = sum_emb[f];
            feat[K + f] = 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }

        if (H) {
            for (int h = 0; h < H; h++) {
                float acc = b1[h];
                for (int f = 0; f < 2 * K; f++) acc += feat[f] * W1[(long)f * H + h];
                hidden[h] = acc > 0.0f ? acc : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
                scores[c] = acc;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int f = 0; f < 2 * K; f++) acc += feat[f] * W1[f * C + c];
                scores[c] = acc;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```