```hypothesis
Family: label-embed — byte embeddings + positional embeddings + linear classifier.
Why: Character prediction benefits from sharing statistics across positions (e.g., 'a' and 'b' behave similarly) while retaining position sensitivity. Factorizing the 16×256×65 weight tensor into (256+16)×D embeddings and a D×16×65 classifier drastically reduces parameters (~10k vs 266k), improves generalization on 24k examples, and keeps inference fast (dense 256-D dot products). The additive position+byte embedding preserves position information unlike a pure bag-of-embeddings.
Failure signal: Dev accuracy ≤ 0.3375 (label-linear) would show additive embeddings cannot capture the required position–byte interactions for this task.
```

```python
"""label-embed: byte embeddings + positional embeddings + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports: magic 0x44424D45, d, D, C; float32 byte_emb[256][D], pos_emb[d][D], W[d*D][C], b[C]."""
import json, math, struct, sys

import numpy as np

D = 16          # embedding dimension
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Embeddings: byte_emb[256, D], pos_emb[d, D]
    byte_emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    pos_emb  = (rng.normal(0, 0.01, (d, D))).astype(np.float32)
    # Classifier: W[d*D, C], b[C]
    W = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, C))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = xb.shape[0]

            # Forward: build concatenated embeddings [m, d*D]
            # xb: [m, d] uint8
            # byte_emb[xb] -> [m, d, D], add pos_emb[None, :, :] -> [m, d, D], reshape -> [m, d*D]
            emb = byte_emb[xb] + pos_emb[None, :, :]          # [m, d, D]
            z = emb.reshape(m, d * D)                          # [m, d*D]
            logits = z @ W + b                                 # [m, C]

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_logits = (probs / m).astype(np.float32)       # [m, C]

            # Gradients
            grad_W = z.T @ grad_logits + L2 * W                # [d*D, C]
            grad_b = grad_logits.sum(axis=0)                   # [C]
            grad_z = grad_logits @ W.T                         # [m, d*D]
            grad_emb = grad_z.reshape(m, d, D)                 # [m, d, D]

            # grad_byte_emb: scatter-add over batch positions
            grad_byte = np.zeros_like(byte_emb)
            np.add.at(grad_byte, xb, grad_emb)                 # [256, D]
            grad_byte += L2 * byte_emb

            grad_pos = grad_emb.sum(axis=0) + L2 * pos_emb     # [d, D]

            grads = [grad_byte, grad_pos, grad_W, grad_b]

            # Adam update
            t = 0
            for p, g, (m_adam, v_adam) in zip(params, grads, state):
                t += 1
                m_adam *= 0.9; m_adam += 0.1 * g
                v_adam *= 0.999; v_adam += 0.001 * g * g
                m_hat = m_adam / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, C; byte_emb, pos_emb, W, b (all float32 LE)
    out = struct.pack("<4i", 0x44424D45, d, D, C)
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
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic 0x44424D45, int32 d, D, C; float32 byte_emb[256][D], pos_emb[d][D], W[d*D][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x44424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (256L * D + (long)d * D + (long)d * D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *byte_emb = (const float *)(hd + 4);
    const float *pos_emb  = byte_emb + 256L * D;
    const float *W        = pos_emb  + (long)d * D;
    const float *b        = W        + (long)d * D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding z = [byte_emb[xi[0]]+pos_emb[0], ..., byte_emb[xi[d-1]]+pos_emb[d-1]]
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + (long)xi[j] * D;
            const float *pe = pos_emb  + (long)j * D;
            float *zj = z + (long)j * D;
            for (int k = 0; k < D; k++) zj[k] = be[k] + pe[k];
        }

        // scores = z @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int idx = 0; idx < d * D; idx++) {
            float zv = z[idx];
            if (zv == 0.0f) continue;
            const float *wcol = W + (long)idx * C;
            for (int c = 0; c < C; c++) scores[c] += zv * wcol[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```