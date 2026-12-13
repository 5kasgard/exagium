```hypothesis
Family: label-embmlp (positional embedding + one hidden ReLU layer).  
Why: Character prediction benefits from distributed representations that share statistical strength across the 65-symbol alphabet and 16 context positions. A learned embedding per position captures positional n-gram statistics continuously, while a modest hidden layer models non-linear interactions. This should surpass fixed-count n-grams (label-kn) on the 24k training set.  
Failure signal: Dev accuracy ≤ 0.5157 (label-kn's score) or inference cost > 2× label-linear.
```

```python
"""label-embmlp: positional embeddings + one ReLU hidden layer.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Weights format (little-endian):
  uint32 magic=0x454D424D ('EMBM'), int32 d, E, H, C
  float32 emb[d][256][E]       # position, byte, embedding
  float32 W1[d*E][H], b1[H]
  float32 W2[H][C], b2[C]"""
import json, math, struct, sys

import numpy as np

# Hard-coded hyper-parameters (chosen on tuning split offline)
E = 32          # embedding dimension
H = 128         # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # He initialization for embeddings and weights
    emb = (rng.normal(0, math.sqrt(2.0 / 256), (d, 256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # embeddings: (B, d, E)
        e = emb[Xb, np.arange(d)]      # fancy indexing: (B, d, E)
        flat = e.reshape(B, d * E)     # (B, d*E)
        h = flat @ W1 + b1             # (B, H)
        h = np.maximum(h, 0)           # ReLU
        logits = h @ W2 + b2           # (B, C)
        return logits, h, flat

    def loss_grad(logits, yb):
        # logits (B, C), yb (B,)
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_log)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs  # dL/dlogits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, flat = forward(Xb)
            dlogits = loss_grad(logits, yb)          # (B, C)

            # gradients
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T
            dh[h <= 0] = 0.0                         # ReLU grad
            dW1 = flat.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)

            # embedding gradients: scatter-add
            demb = np.zeros_like(emb)
            dflat = dh @ W1.T                        # (B, d*E)
            dflat = dflat.reshape(B, d, E)
            # vectorized scatter using np.add.at
            for j in range(d):
                np.add.at(demb[j], Xb[:, j], dflat[:, j])

            grads = [demb, dW1, db1, dW2, db2]

            # Adam update with gradient clipping
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                # clip global norm per parameter tensor
                gn = np.linalg.norm(g)
                if gn > CLIP:
                    g *= CLIP / gn
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x454D424D
    header = struct.pack("<5i", magic, d, E, H, C)
    # flatten embeddings to (d, 256, E) in C order
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index 0..64).
 * Weights layout (little-endian):
 *   uint32 magic=0x454D424D, int32 d, E, H, C
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H], b1[H]
 *   float32 W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0 || C <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    expected *= 4; /* float32 bytes */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embed: flat = concat_j emb[j][xi[j]] */
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = flat + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        /* hidden layer: h = ReLU(flat @ W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += flat[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* output layer: logits = h @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(flat); free(h); free(logits);
    return 0;
}
```