```hypothesis
Family: label-cnn1d (1D convolution on embedded bytes)
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in a 64-sample sequence. A small 1D CNN with byte embeddings captures shift-invariant local motifs better than per-byte linear models, while staying extremely lightweight (≈1.4k parameters). The embedding+conv+global-pool+linear pipeline is deterministic, fast to train, and inference is a few hundred FLOPs/item.
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear, the family does not meet its goal.
```

```python
"""label-cnn1d: 1D CNN on learned byte embeddings for fixed-length byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256→E) → Conv1D(E→F, kernel K, stride 1, no padding) → ReLU → GlobalAvgPool → Linear(F→C).
Hyperparameters (fixed, chosen on card's tuning split): E=4, K=5, F=16, C=2.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Weights layout (little-endian):
  magic(0x434E4E31), d, E, K, F, C (6 int32)
  embed[256*E] (float32)
  conv_w[F*E*K], conv_b[F] (float32)
  fc_w[F*C], fc_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

E, K, F, C = 4, 5, 16, 2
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
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Embedding: 256 x E
    embed = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # Conv: F x E x K
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # FC: F x C
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, d) uint8
        B = xb.shape[0]
        # Embedding lookup: (B, d, E)
        emb = embed[xb]
        # Conv1D: (B, d-K+1, F)
        out_len = d - K + 1
        conv_out = np.zeros((B, out_len, F), np.float32)
        for f in range(F):
            for t in range(out_len):
                window = emb[:, t:t+K, :]  # (B, K, E)
                conv_out[:, t, f] = np.sum(window * conv_w[f].T, axis=(1,2)) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pool: (B, F)
        pool = conv_out.mean(axis=1)
        # Linear
        logits = pool @ fc_w + fc_b
        return logits, emb, conv_out, pool

    def backward(emb, conv_out, pool, xb, yy, logits):
        B = xb.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        probs /= B  # (B, C)

        # fc_w, fc_b grads
        grad_fc_w = pool.T @ probs + L2 * fc_w
        grad_fc_b = probs.sum(axis=0)

        # pool grad
        grad_pool = probs @ fc_w.T  # (B, F)

        # conv_out grad (before pool): (B, out_len, F)
        out_len = d - K + 1
        grad_conv_out = grad_pool[:, None, :] / out_len
        # ReLU grad
        grad_conv_out *= (conv_out > 0)

        # conv_w, conv_b grads
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            grad_conv_b[f] = grad_conv_out[:, :, f].sum()
            for t in range(out_len):
                window = emb[:, t:t+K, :]  # (B, K, E)
                g = grad_conv_out[:, t, f:f+1]  # (B, 1)
                grad_conv_w[f] += np.sum(g[:, :, None] * window, axis=0).T  # (E, K)
        grad_conv_w += L2 * conv_w

        # emb grad (through conv)
        grad_emb = np.zeros_like(emb)
        for f in range(F):
            for t in range(out_len):
                g = grad_conv_out[:, t, f:f+1]  # (B, 1)
                w = conv_w[f]  # (E, K)
                grad_emb[:, t:t+K, :] += g[:, :, None] * w.T[None, :, :]

        # embed grad (accumulate from emb)
        grad_embed = np.zeros_like(embed)
        np.add.at(grad_embed, xb, grad_emb)
        return [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = X[idx], y[idx]
            logits, emb, conv_out, pool = forward(xb)
            grads = backward(emb, conv_out, pool, xb, yy, logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<6i", 0x434E4E31, d, E, K, F, C)
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: see train.py. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || E != 4 || K != 5 || F != 16 || C != 2) { fprintf(stderr, "unexpected hyperparameters\n"); return 3; }
    long expected = 24 + 4L * (256L * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = embed + xi[t] * E;
            memcpy(emb + t * E, e, E * sizeof(float));
        }

        // Conv1D + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * E * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb + (t + kk) * E;
                    for (int ee = 0; ee < E; ee++) {
                        sum += e[ee] * w[ee * K + kk];
                    }
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += conv_out[t * F + f];
            pool[f] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```