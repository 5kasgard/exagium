```hypothesis
Family: label-embed (per-position byte embeddings + linear classifier)
Why: The 16-byte context consists of categorical bytes; one-hot linear (label-linear) uses 4096 features but cannot share statistical strength across byte values. Embeddings factorize the weight matrix (16×256×D + 16×D×65 params), capturing similarity between byte values and position-specific effects, which should improve generalization for character-level language modeling.
Failure: If dev accuracy ≤ 0.3375 (label-linear), the embedding bottleneck or linear top layer is insufficient for this task.
```
```python
"""label-embed: per-position byte embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: int32 magic 0x454D4244, d, D, C; float32 embed[d][256][D], W[(d*D)][C], b[C]."""
import json, math, struct, sys

import numpy as np

D = 16                 # embedding dimension per position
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # embeddings: (d, 256, D)
    embed = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    # output weights: (d*D, C), bias: (C,)
    W = (rng.normal(0, 0.01, (d * D, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [embed, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        # logits: (batch, C), yy: (batch,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]          # (batch,)
            batch_size = xb.shape[0]

            # gather embeddings: for each position j, get embed[j, xb[:, j]] -> (batch, D)
            # then concatenate to (batch, d*D)
            z = np.empty((batch_size, d * D), dtype=np.float32)
            for j in range(d):
                z[:, j*D:(j+1)*D] = embed[j, xb[:, j]]

            logits = z @ W + b
            g = softmax_grad(logits, yb)                    # (batch, C)

            # gradients
            grad_W = z.T @ g + L2 * W                       # (d*D, C)
            grad_b = g.sum(axis=0) + L2 * b                 # (C,)
            grad_z = g @ W.T                                # (batch, d*D)

            # gradient for embeddings
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                # grad_z[:, j*D:(j+1)*D] is (batch, D)
                # we need to accumulate per (j, byte value)
                # Use np.add.at for scatter-add
                np.add.at(grad_embed[j], xb[:, j], grad_z[:, j*D:(j+1)*D])
            grad_embed += L2 * embed

            grads = [grad_embed, grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x454D4244  # 'EMBD'
    out = struct.pack("<4i", magic, d, D, C)
    out += embed.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: int32 magic 0x454D4244, d, D, C; float32 embed[d][256][D], W[(d*D)][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * D
        + 4L * d * D * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 4);
    const float *W = embed + (long)d * 256 * D;
    const float *b = W + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(scores, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = embed + ((long)j * 256 + v) * D;
            for (int k = 0; k < D; k++) {
                float ek = e[k];
                const float *w = W + ((long)(j * D + k)) * C;
                for (int c = 0; c < C; c++) scores[c] += ek * w[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```