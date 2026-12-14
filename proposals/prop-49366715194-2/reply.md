```hypothesis
Family: label-emb (embedding-based linear model). Each of the 14 byte features gets a learned 8-d embedding; embeddings are concatenated and fed to a linear layer. This captures categorical similarities better than one-hot linear while staying extremely fast. Failure: dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ label-linear (719).
```
```python
"""label-emb: embedding + linear for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

E = 8                     # embedding dimension per feature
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
    d = card["input"]["bytes"]          # 14
    C = card["classes"]                 # 2
    rng = np.random.default_rng(SEED)

    # Embedding tables: one per feature, shape (d, 256, E)
    fan_in = 256.0
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32)

    # Linear layer on concatenated embeddings: (d*E, C)
    fan_in_lin = d * E
    W = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / fan_in_lin)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yy = y[idx]                 # (B,)

            # Forward: embeddings -> concat -> linear
            # emb[xb] has shape (B, d, E)
            emb_lookup = emb[xb]        # advanced indexing
            flat = emb_lookup.reshape(len(idx), -1)   # (B, d*E)
            logits = flat @ W + b       # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)   # (B, C)

            # Backprop
            grad_W = flat.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ W.T                        # (B, d*E)
            grad_emb_lookup = grad_flat.reshape(len(idx), d, E)  # (B, d, E)

            # Accumulate gradients for embedding tables
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, (xb[:, :, None], np.arange(E)), grad_emb_lookup.transpose(0, 2, 1))
            # The above is wrong; simpler: loop over features (d=14 is tiny)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_emb_lookup[:, j, :])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W, grad_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Serialize weights
    # Magic: 0x454D424C ('L''B''M''E' little-endian)
    # d, E, C as int32
    # embeddings: d * 256 * E float32 (row-major: feature, value, dim)
    # W: (d*E) * C float32
    # b: C float32
    out = struct.pack("<4i", 0x454D424C, d, E, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output: 1 byte (class index 0 or 1).
 * Weights format (little-endian):
 *   uint32_t magic (0x454D424C), d, E, C
 *   float emb[d][256][E]
 *   float W[d*E][C]
 *   float b[C] */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C != 2 || d != 14 || E != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, src, E * sizeof(float));
        }

        // Linear layer
        scores[0] = b[0]; scores[1] = b[1];
        for (int c = 0; c < C; c++) {
            for (int m = 0; m < d * E; m++) {
                scores[c] += concat[m] * W[(long)m * C + c];
            }
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```