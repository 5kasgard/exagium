```hypothesis
Family: embedding-linear (fixed-size per-feature embeddings + linear classifier).
Why: Adult has 14 features, each quantized to 256 values. A linear model on one-hot/categorical encodings (label-linear) ignores non-linear ordinal relationships. Learning a small dense embedding (D=4) per feature captures non-linear ordinal effects and reduces high-cardinality categorical dimensions, while staying a simple linear model on top. Inference is ~14*D*C=112 multiply-adds per item, cheaper than label-mlp16. If dev accuracy ≤ label-linear (0.8524) or cost exceeds label-linear, the hypothesis fails.
```
```python
"""Embedding-linear family: per-feature 256xD embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x454D4244, d, D, C; float32 E[d][256][D], W[d][D][C], b[C]."""
import json, math, struct, sys

import numpy as np

D = 4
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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    E = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)   # embeddings
    W = (rng.normal(0, 0.01, (d, D, C))).astype(np.float32)      # linear weights per feature
    b = np.zeros(C, np.float32)

    # Adam state
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    n = X.shape[0]
    # precompute feature offsets for flat embedding lookup
    feat_off = np.arange(d, dtype=np.int32) * 256
    E_flat = E.reshape(d * 256, D)
    W_big = W.reshape(d * D, C)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                     # (B, d)
            yb = y[idx]
            B = len(idx)

            # flat indices for embedding lookup: (B, d) -> (B*d,)
            flat_idx = (xb + feat_off).ravel()
            emb = E_flat[flat_idx].reshape(B, d * D)   # (B, d*D)

            logits = emb @ W_big + b       # (B, C)
            # softmax + cross-entropy gradient
            maxlog = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlog)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                     # (B, C) gradient wrt logits

            # gradients
            grad_W_big = emb.T @ probs                     # (d*D, C)
            grad_b = probs.sum(axis=0)                     # (C,)
            grad_emb = probs @ W_big.T                     # (B, d*D)
            grad_emb_flat = grad_emb.reshape(B * d, D)     # (B*d, D)

            # accumulate embedding gradients (using add.at for repeated indices)
            grad_E_flat = np.zeros_like(E_flat)
            np.add.at(grad_E_flat, flat_idx, grad_emb_flat)

            grad_E = grad_E_flat.reshape(d, 256, D)
            grad_W = grad_W_big.reshape(d, D, C)

            # L2 regularization
            grad_E += L2 * E
            grad_W += L2 * W
            grad_b += L2 * b

            t += 1
            # Adam updates
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [
                (E, grad_E, mE, vE),
                (W, grad_W, mW, vW),
                (b, grad_b, mb, vb),
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    magic = 0x454D4244  # 'EMBD'
    out = struct.pack("<4i", magic, d, D, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Embedding-linear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 14 || C < 1 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) score[c] = b[c];

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = E + ((long)j * 256 + v) * D;
            const float *w = W + ((long)j * D * C);
            for (int u = 0; u < D; u++) {
                float eu = e[u];
                for (int c = 0; c < C; c++) score[c] += eu * w[(long)u * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```