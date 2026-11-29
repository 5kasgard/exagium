```hypothesis
Family: label-embed (shared byte embeddings + positional embeddings + linear classifier).
Why: The task is next-character prediction from 16 bytes. A factorized linear model (shared 256×E byte embeddings plus 16×E positional embeddings, concatenated and fed to a linear layer) captures character similarities and positional effects with far fewer parameters (≈42k vs 266k) than the full one-hot linear model, improving generalization on this small dataset while keeping inference fast (≈33k FLOPs/item).
Failure signal: If dev accuracy ≤ 0.3375 (label-linear), the factorization is too restrictive for this task.
```

```python
"""label-embed: shared byte embeddings + positional embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split conceptually)
E = 32                     # embedding dimension
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x454D424C         # 'EMBL' in little-endian bytes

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
    # Parameters: byte_emb[256, E], pos_emb[d, E], W[d*E, C], b[C]
    byte_emb = rng.normal(0, 1.0/math.sqrt(E), (256, E)).astype(np.float32)
    pos_emb  = rng.normal(0, 1.0/math.sqrt(E), (d, E)).astype(np.float32)
    W = rng.normal(0, math.sqrt(2.0/(d*E + C)), (d*E, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, W, b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward: build hidden = concat_j (byte_emb[xb[:,j]] + pos_emb[j])
            hidden = np.zeros((B, d*E), np.float32)
            for j in range(d):
                hidden[:, j*E:(j+1)*E] = byte_emb[xb[:, j]] + pos_emb[j]

            scores = hidden @ W + b                 # (B, C)
            # Softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                               # (B, C)

            # Gradients
            grad_W = hidden.T @ probs + L2 * W       # (d*E, C)
            grad_b = probs.sum(axis=0)               # (C,)
            grad_hidden = probs @ W.T                # (B, d*E)

            grad_byte_emb = np.zeros_like(byte_emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            for j in range(d):
                gj = grad_hidden[:, j*E:(j+1)*E]     # (B, E)
                np.add.at(grad_byte_emb, xb[:, j], gj)
                grad_pos_emb[j] = gj.sum(axis=0)

            grads = [grad_byte_emb, grad_pos_emb, grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, E, C
    out = struct.pack("<4i", MAGIC, d, E, C)
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || E < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (256L * E + (long)d * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *byte_emb = (const float *)(hd + 4);
    const float *pos_emb  = byte_emb + 256L * E;
    const float *W        = pos_emb  + (long)d * E;
    const float *b        = W        + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * (size_t)d * E);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build hidden = concat_j (byte_emb[xi[j]] + pos_emb[j])
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + (size_t)xi[j] * E;
            const float *pe = pos_emb  + (size_t)j * E;
            float *hj = hidden + (size_t)j * E;
            for (int e = 0; e < E; e++) hj[e] = be[e] + pe[e];
        }

        // scores = hidden @ W + b
        memcpy(scores, b, C * sizeof(float));
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int k = 0; k < d * E; k++) sum += hidden[k] * W[(size_t)k * C + c];
            scores[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```