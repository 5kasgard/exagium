```hypothesis
Family: label-emb (embedding-based logistic regression). Each of the 14 byte features gets a learned 8-dim embedding (256 values per feature). Concatenated embeddings feed a linear 2-class classifier. This captures feature-value similarities, reduces dimensionality vs one-hot, and is extremely fast at inference. Expect dev accuracy >0.8524 (label-linear) with lower Ir/item. Failure: if embeddings don't improve over one-hot linear (dev accuracy ≤0.8524).
```

```python
"""label-emb: embedding-based logistic regression for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Format: magic 0x454D4244, d, E, C; float32 embeddings[d][256][E], W[C][d*E], b[C]."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dimension
SEED = 1
LR = 0.01
BATCH = 256
EPOCHS = 20
L2 = 1e-5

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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # embeddings: list of (256, E) per feature
    emb = [rng.normal(0, 0.01, (256, E)).astype(np.float32) for _ in range(d)]
    # output weights: (C, d*E)
    W = rng.normal(0, 0.01, (C, d * E)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    params = emb + [W, b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # forward: gather embeddings
            # shape (bs, d, E)
            emb_batch = np.stack([emb[j][xb[:, j]] for j in range(d)], axis=1).astype(np.float32)
            flat = emb_batch.reshape(bs, d * E)  # (bs, d*E)
            logits = flat @ W.T + b  # (bs, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs  # (bs, C)

            # gradients
            grad_W = grad_logits.T @ flat + L2 * W  # (C, d*E)
            grad_b = grad_logits.sum(axis=0)        # (C,)

            # gradient wrt flat embeddings
            grad_flat = grad_logits @ W  # (bs, d*E)
            grad_emb_batch = grad_flat.reshape(bs, d, E)  # (bs, d, E)

            # accumulate per-feature embedding gradients
            grad_emb = [np.zeros((256, E), np.float32) for _ in range(d)]
            for j in range(d):
                vals = xb[:, j]
                np.add.at(grad_emb[j], vals, grad_emb_batch[:, j, :])
            # L2 on embeddings
            for j in range(d):
                grad_emb[j] += L2 * emb[j]

            # Adam update
            grads = grad_emb + [grad_W, grad_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    # header: magic, d, E, C
    out = struct.pack("<4i", 0x454D4244, d, E, C)
    for j in range(d):
        out += emb[j].astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index.
 * Weights format: magic 0x454D4244, int32 d, E, C; float32 emb[d][256][E], W[C][d*E], b[C]. */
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
    int d = hd[1], E = hd[2], C = hd[3];
    if (d <= 0 || E <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * E
        + 4L * C * d * E
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)C * d * E;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = (float *)malloc(sizeof(float) * d * E);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(flat + (long)j * E, e, sizeof(float) * E);
        }
        // compute scores
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wc = W + (long)c * d * E;
            for (int f = 0; f < d * E; f++) sum += wc[f] * flat[f];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(flat); free(scores);
    return 0;
}
```