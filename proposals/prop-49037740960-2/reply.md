```hypothesis
Family: label-emb (factorized linear model with learned embeddings).  
Why: The adult task has 9 categorical columns (255 values each) and 5 ordinal columns. label-linear uses one-hot for categoricals (high-dimensional, no similarity) and z-scoring for ordinals. label-emb learns a 4-d embedding per categorical value and a 4-d projection per ordinal feature, then a linear classifier on the concatenated 56-d vector. This captures category similarities with fewer parameters (9k vs 7k) and same inference cost as label-linear (H=0).  
Failure signal: dev accuracy ≤ 0.8524 (label-linear) means the factorization does not help here.
```

```python
"""label-emb: factorized linear model for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Learns per-categorical embeddings (E=4) and per-ordinal projection vectors (E=4),
then a linear layer on the concatenated 56-d representation.
Exported in label-linear format (magic 0x54424C31, H=0) so the same infer.c works."""
import json, math, struct, sys

import numpy as np

E = 4                 # embedding/projection dimension
SEED = 1
LR, L2, BATCH, EPOCHS = 0.01, 1e-4, 64, 20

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
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    # Statistics for ordinal features
    mu = np.zeros(d, np.float64)
    sd = np.ones(d, np.float64)
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu[j], sd[j] = v.mean(), v.std() or 1.0

    # Parameters
    emb = {}          # categorical: (256, E)
    proj = {}         # ordinal: (E,)
    for j, t in enumerate(types):
        if t == "categorical":
            emb[j] = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
        else:
            proj[j] = (rng.uniform(-1, 1, E) * math.sqrt(6.0 / E)).astype(np.float32)
    H = d * E
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # Adam state
    params = []
    for j in range(d):
        if types[j] == "categorical":
            params.append(emb[j])
        else:
            params.append(proj[j])
    params.append(W2)
    params.append(b2)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    idx = np.arange(n)
    t = 0
    for _ in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            bs = xb.shape[0]

            # Build hidden representation (bs, H)
            h = np.zeros((bs, H), np.float32)
            for j, typ in enumerate(types):
                off = j * E
                if typ == "categorical":
                    h[:, off:off+E] = emb[j][xb[:, j]]
                else:
                    val = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                    h[:, off:off+E] = val[:, None] * proj[j][None, :]

            # Logits and gradient
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # Gradients
            grad_W2 = h.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)
            grad_h = probs @ W2.T

            grads = []
            for j, typ in enumerate(types):
                off = j * E
                gh = grad_h[:, off:off+E]
                if typ == "categorical":
                    g_emb = np.zeros((256, E), np.float32)
                    np.add.at(g_emb, xb[:, j], gh)
                    grads.append(g_emb)
                else:
                    val = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                    g_proj = (gh * val[:, None]).sum(axis=0)
                    grads.append(g_proj)
            grads.append(grad_W2)
            grads.append(grad_b2)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build T table: d x 256 x C
    T = np.zeros((d, 256, C), np.float32)
    for j, typ in enumerate(types):
        off = j * E
        W2_j = W2[off:off+E, :]
        if typ == "categorical":
            T[j] = emb[j] @ W2_j
        else:
            for v in range(256):
                T[j, v] = ((v - mu[j]) / sd[j]) * (proj[j] @ W2_j)

    # Write weights.bin (label-linear format, H=0)
    magic = 0x54424C31  # "TBL1"
    W = C
    header = struct.pack("<4i", magic, d, 0, C)
    body = T.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-emb infer.c: identical to label-linear (H=0) but with own magic EMB1.
 * ./infer weights.bin in.rec N
 * Reads N input records (d bytes each), writes N output records (1 byte class). */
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
    if (nw < 16 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H != 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int W = C;
    long expected = 16 + 4L * ((long)d * 256 * W + W);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```