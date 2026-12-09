```hypothesis
Family: label-emb (embedding-based linear model). All 14 features are treated as categorical with 256 possible values (ordinal bins 0-254, categorical indices 0-254 plus 255=unseen). Each feature gets a learned embedding vector of size E=8; embeddings are concatenated (14*E=112) and fed to a linear layer (2 classes). This captures non-linear ordinal effects and compresses high-cardinality categoricals, improving over label-linear's single weight per ordinal feature while staying faster than MLPs. If dev accuracy ≤0.8524 or Ir/item ≥2000, the hypothesis fails.
```
```python
"""label-emb: embedding-based linear model for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 14 features, each with 256-entry embedding table (dim E=8).
Concatenated embeddings (112-dim) -> linear layer (2 classes). Adam lr=3e-3, L2=1e-4, batch=64,
epochs=min(100, ceil(600000/n)). Weights: magic 0x454D424C, d, E, C; float32 embeddings[d*256*E], W[C*d*E], b[C]."""
import json, math, struct, sys

import numpy as np

E = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x454D424C  # 'EMBL' little-endian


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
    assert d == 14 and C == 2

    rng = np.random.default_rng(SEED)
    # embeddings: list of d arrays (256, E)
    emb = [rng.standard_normal((256, E), dtype=np.float32) * 0.01 for _ in range(d)]
    W = rng.standard_normal((C, d * E), dtype=np.float32) * 0.01
    b = np.zeros(C, dtype=np.float32)

    params = emb + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)
            # concatenate embeddings
            z = np.empty((bs, d * E), dtype=np.float32)
            for j in range(d):
                z[:, j*E:(j+1)*E] = emb[j][xb[:, j]]
            # forward
            logits = z @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs

            # gradients
            grad_W = grad_logits.T @ z + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_z = grad_logits @ W  # (bs, d*E)
            grad_emb = [np.zeros_like(e) for e in emb]
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_z[:, j*E:(j+1)*E])
            grad_emb = [g + L2 * e for g, e in zip(grad_emb, emb)]

            grads = grad_emb + [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, d, E, C)
    for e in emb:
        out += e.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per feature). Output: 1 byte class index.
 * Weights format: magic(0x454D424C), d, E, C (int32 each);
 *   embeddings: d * 256 * E float32 (feature-major: feature 0..d-1, each 256*E);
 *   W: C * d * E float32 (row-major: class 0..C-1);
 *   b: C float32. */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 14 || E != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)C * d * E + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)C * d * E;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * E);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = z + j * E;
            for (int e = 0; e < E; e++) dst[e] = src[e];
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W + c * d * E;
            for (int m = 0; m < d * E; m++) sum += w[m] * z[m];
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