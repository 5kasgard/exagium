```hypothesis
Family: label-emblinear (embedding + linear).  
Why: Character-level next-byte prediction benefits from distributed representations that capture semantic similarity between characters (e.g., vowels, punctuation) and positional context, which one-hot linear models cannot. A small embedding dimension (E=8) reduces parameters (16*256*8 + 128*65 ≈ 40K vs 4096*65 ≈ 266K) while enabling generalization. This should beat label-linear's 0.3375 dev accuracy at similar or lower inference cost (128 features vs 4096).  
Failure: If dev accuracy ≤ 0.3375 or inference cost (instructions/item) exceeds label-linear, the embedding approach does not help for this task.
```

```python
"""label-emblinear: embedding + linear for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x45424D4C, d, E, C; float32 embeddings[d][256][E], W[d*E][C], b[C]."""
import json, math, struct, sys

import numpy as np

E = 8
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize embeddings: list of d arrays (256, E)
    embeddings = []
    for _ in range(d):
        lim = math.sqrt(6.0 / (256 + E))
        emb = rng.uniform(-lim, lim, (256, E)).astype(np.float32)
        embeddings.append(emb)

    # Initialize linear layer
    in_dim = d * E
    lim = math.sqrt(6.0 / (in_dim + C))
    W = rng.uniform(-lim, lim, (in_dim, C)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Pack params for Adam
    params = embeddings + [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            batch = len(yb)

            # Forward: build concatenated embeddings
            concat = np.zeros((batch, in_dim), np.float32)
            for j in range(d):
                concat[:, j*E:(j+1)*E] = embeddings[j][Xb[:, j]]

            logits = concat @ W + b
            # Softmax
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Gradient of loss w.r.t logits
            grad_logits = probs
            grad_logits[np.arange(batch), yb] -= 1.0
            grad_logits /= batch

            # Backward
            grad_W = concat.T @ grad_logits
            grad_b = grad_logits.sum(axis=0)
            grad_concat = grad_logits @ W.T  # (batch, in_dim)

            grad_embeddings = []
            for j in range(d):
                grad_emb = np.zeros((256, E), np.float32)
                np.add.at(grad_emb, Xb[:, j], grad_concat[:, j*E:(j+1)*E])
                grad_embeddings.append(grad_emb)

            # L2 regularization
            all_grads = grad_embeddings + [grad_W, grad_b]
            for p, gr in zip(params, all_grads):
                gr += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, all_grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    MAGIC = 0x45424D4C  # 'LMBE' little-endian
    header = struct.pack("<4i", MAGIC, d, E, C)
    emb_bytes = b"".join(emb.astype("<f4").tobytes() for emb in embeddings)
    W_bytes = W.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + W_bytes + b_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-emblinear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic(0x45424D4C), d, E, C (int32); then embeddings[d][256][E], W[d*E][C], b[C] (float32). */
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
    if (nw < 16 || hd[0] != 0x45424D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || E < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)d * E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *base = (const float *)(hd + 4);
    const float **emb = malloc(d * sizeof(float *));
    for (int j = 0; j < d; j++) {
        emb[j] = base + (long)j * 256 * E;
    }
    const float *W = base + (long)d * 256 * E;
    const float *b = W + (long)d * E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc((long)d * E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *row = emb[j] + (long)xi[j] * E;
            for (int e = 0; e < E; e++) concat[(long)j * E + e] = row[e];
        }

        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int k_idx = 0; k_idx < d * E; k_idx++) {
            float val = concat[k_idx];
            if (val != 0.0f) {
                const float *w_row = W + (long)k_idx * C;
                for (int c = 0; c < C; c++) logits[c] += val * w_row[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```