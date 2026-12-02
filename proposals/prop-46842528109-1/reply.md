```hypothesis
We propose label-embed-mlp2: per-position embeddings (16×65×H1) fed into two ReLU hidden layers (H1→H2→65). This captures high-order character interactions better than n-grams while staying tiny: with H1=64, H2=64 the model has ~75k parameters and ~8k multiply-adds per prediction. It should exceed Kneser-Ney's 0.5157 dev accuracy because embeddings learn distributed representations and two hidden layers model non-linear context composition. If dev accuracy ≤0.52 or CPU cost >10× label-linear, the hypothesis fails.
```

```python
"""label-embed-mlp2: per-position embeddings + two ReLU hidden layers.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Weights format (little-endian):
  magic(0x454D4232), d, V, H1, H2, C (int32)
  embed[d][V][H1], bias1[H1], W2[H1][H2], bias2[H2], W3[H2][C], bias3[C] (float32)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
H1, H2 = 64, 64
LR, L2 = 1e-3, 1e-5
BATCH = 64
EPOCHS = 12
VOCAB = 65  # only the 65 classes appear in data


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (float32)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == VOCAB

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.normal(0, 0.01, (d, VOCAB, H1))).astype(np.float32)
    bias1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    bias2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    bias3 = np.zeros(C, np.float32)

    params = [embed, bias1, W2, bias2, W3, bias3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward
            # embed_sum: (bsz, H1)
            embed_sum = np.zeros((bsz, H1), np.float32)
            for j in range(d):
                embed_sum += embed[j, xb[:, j]]
            h1_pre = embed_sum + bias1
            h1 = np.maximum(h1_pre, 0, dtype=np.float32)
            h2_pre = h1 @ W2 + bias2
            h2 = np.maximum(h2_pre, 0, dtype=np.float32)
            logits = h2 @ W3 + bias3

            # Loss gradient
            g = softmax_cross_entropy_grad(logits, yb)  # (bsz, C)

            # Backward
            # Output layer
            grad_W3 = h2.T @ g
            grad_bias3 = g.sum(axis=0)
            dh2 = g @ W3.T

            # Hidden layer 2
            dh2_pre = dh2 * (h2_pre > 0)
            grad_W2 = h1.T @ dh2_pre
            grad_bias2 = dh2_pre.sum(axis=0)
            dh1 = dh2_pre @ W2.T

            # Hidden layer 1
            dh1_pre = dh1 * (h1_pre > 0)
            grad_bias1 = dh1_pre.sum(axis=0)
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                # accumulate gradient for each position's embedding
                # dh1_pre shape (bsz, H1), xb[:,j] gives vocab indices
                np.add.at(grad_embed[j], xb[:, j], dh1_pre)

            grads = [grad_embed, grad_bias1, grad_W2, grad_bias2, grad_W3, grad_bias3]

            # Adam update with L2
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x454D4232  # "EMB2"
    header = struct.pack("<6i", magic, d, VOCAB, H1, H2, C)
    # Flatten in order: embed, bias1, W2, bias2, W3, bias3
    body = (embed.astype("<f4").tobytes() +
            bias1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            bias2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() +
            bias3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp2 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (0..64). Output record: 1 byte class index. */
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
    if (nw < 24 || hd[0] != 0x454D4232) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], V = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || V != 65 || C != 65 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 24 + 4L * ((long)d * V * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *bias1 = embed + (long)d * V * H1;
    const float *W2 = bias1 + H1;
    const float *bias2 = W2 + (long)H1 * H2;
    const float *W3 = bias2 + H2;
    const float *bias3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float h1_pre[H1], h1[H1], h2_pre[H2], h2[H2], logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h1_pre = bias1
        for (int u = 0; u < H1; u++) h1_pre[u] = bias1[u];
        // add embeddings
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * V + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1_pre[u] += e[u];
        }
        // ReLU h1
        for (int u = 0; u < H1; u++) h1[u] = h1_pre[u] > 0.0f ? h1_pre[u] : 0.0f;
        // h2_pre = h1 * W2 + bias2
        for (int v = 0; v < H2; v++) {
            float sum = bias2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2_pre[v] = sum;
        }
        // ReLU h2
        for (int v = 0; v < H2; v++) h2[v] = h2_pre[v] > 0.0f ? h2_pre[v] : 0.0f;
        // logits = h2 * W3 + bias3
        for (int c = 0; c < C; c++) {
            float sum = bias3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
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