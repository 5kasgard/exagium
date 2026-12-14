```hypothesis
Family: label-embedmlp — a shallow neural language model with shared byte embeddings and positional encodings.
Why: The task is character-level language modeling on 16-byte contexts. Kneser-Ney (label-kn) excels by capturing n-gram statistics with smoothing. A small feedforward network with learned embeddings can approximate similar statistics while generalizing better to unseen n-grams via distributed representations. Shared embeddings across positions drastically reduce parameters vs. one-hot linear/MLP baselines, allowing a larger hidden layer for the same budget. Positional encodings preserve order information critical for language.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-kn significantly, the family does not meet the goal.
```

```python
"""label-embedmlp: shared byte embeddings + positional encodings -> ReLU hidden -> softmax.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x454D4244, d=16, E, H, C; float32 embed[256][E], pos[16][E], W1[(d*E)][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dimension
H = 128         # hidden units
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 20
CLIP = 1.0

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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    embed = (rng.normal(0, math.sqrt(2.0 / 256), (256, E))).astype(np.float32)
    pos = (rng.normal(0, math.sqrt(2.0 / d), (d, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, pos, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            emb = embed[xb] + pos[None, :, :]          # (B, d, E)
            x = emb.reshape(B, d * E)                  # (B, d*E)
            h = x @ W1 + b1                            # (B, H)
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2                  # (B, C)

            # softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                     # (B, C)

            # backward
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T                 # (B, H)
            grad_h[h <= 0] = 0.0                        # ReLU grad
            grad_W1 = x.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grad_x = grad_h @ W1.T                      # (B, d*E)
            grad_emb = grad_x.reshape(B, d, E)          # (B, d, E)

            # embedding grads: scatter-add
            grad_embed = np.zeros_like(embed)
            grad_pos = np.zeros_like(pos)
            np.add.at(grad_embed, xb.ravel(), grad_emb.reshape(-1, E))
            grad_pos += grad_emb.sum(axis=0)

            grads = [grad_embed, grad_pos, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # export
    magic = 0x454D4244  # 'EMBD'
    hdr = struct.pack("<5i", magic, d, E, H, C)
    out = hdr
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x454D4244, int32 d, E, H, C; float32 embed[256*E], pos[d*E], W1[(d*E)*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + d * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *pos_emb = embed + 256L * E;
    const float *W1 = pos_emb + (long)d * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *x_flat = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed + positional
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            const float *p = pos_emb + (long)j * E;
            float *dst = x_flat + (long)j * E;
            for (int ee = 0; ee < E; ee++) dst[ee] = e[ee] + p[ee];
        }

        // hidden layer: h = ReLU(x_flat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + (long)u;  // column-major? W1 is (d*E, H) row-major in train, so W1[row*H + col]
            // Actually train.py saves W1 as (d*E, H) row-major: W1[row*H + col]
            for (int row = 0; row < d * E; row++) sum += x_flat[row] * w[row * H];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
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