```hypothesis
Family: label-embmlp (embedding MLP). A shared byte embedding (256×32) feeds a 2-layer ReLU MLP (512→128→64→65).
Why: Character-level LM benefits from distributed representations; n-gram models (label-kn) cannot generalize across similar contexts.
Embeddings capture morphological similarities, and two hidden layers model non-linear interactions beyond 16-gram statistics.
Failure signal: dev accuracy ≤ 0.5157 or instructions/item > 100k (≈2× label-linear) would show the approach does not beat
label-kn at reasonable cost.
```

```python
"""label-embmlp: embedding + 2-hidden-layer ReLU MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x4C424D45, d, E, H1, H2, C; then float32 arrays in order:
emb[256*E], W1[d*E*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E, H1, H2 = 32, 128, 64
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

    # Parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Forward
            x_emb = emb[xb]                     # (bs, d, E)
            x_flat = x_emb.reshape(bs, -1)      # (bs, d*E)
            h1 = np.maximum(x_flat @ W1 + b1, 0, dtype=np.float32)
            h2 = np.maximum(h1 @ W2 + b2, 0, dtype=np.float32)
            logits = h2 @ W3 + b3                # (bs, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # Backward
            dW3 = h2.T @ probs + L2 * W3
            db3 = probs.sum(axis=0)
            dh2 = probs @ W3.T
            dh2[h2 <= 0] = 0.0
            dW2 = h1.T @ dh2 + L2 * W2
            db2 = dh2.sum(axis=0)
            dh1 = dh2 @ W2.T
            dh1[h1 <= 0] = 0.0
            dW1 = x_flat.T @ dh1 + L2 * W1
            db1 = dh1.sum(axis=0)
            dx_flat = dh1 @ W1.T                 # (bs, d*E)
            dx_emb = dx_flat.reshape(bs, d, E)   # (bs, d, E)

            # Embedding gradient (scatter add)
            demb = np.zeros_like(emb)
            np.add.at(demb, xb, dx_emb)
            demb += L2 * emb

            grads = [demb, dW1, db1, dW2, db2, dW3, db3]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Serialize
    magic = 0x4C424D45  # 'EMBL' little-endian
    hdr = struct.pack("<6i", magic, d, E, H1, H2, C)
    blob = hdr
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class 0..64).
 * Weights format: magic 0x4C424D45, int32 d,E,H1,H2,C; then float32 arrays:
 * emb[256*E], W1[d*E*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]. */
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
    if (nw < 24 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 24L + 4L * ((long)256 * E + (long)d * E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *W1 = p; p += (long)d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_flat = malloc(sizeof(float) * d * E);
    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + flatten
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(x_flat + j * E, e, E * sizeof(float));
        }

        // Layer 1: x_flat (d*E) -> h1 (H1) with ReLU
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            const float *w = W1 + (long)u;
            for (int v = 0; v < d * E; v++) sum += x_flat[v] * w[v * H1];
            h1_buf[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: h1 (H1) -> h2 (H2) with ReLU
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            const float *w = W2 + (long)u;
            for (int v = 0; v < H1; v++) sum += h1_buf[v] * w[v * H2];
            h2_buf[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: h2 (H2) -> logits (C)
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            const float *w = W3 + (long)c;
            for (int u = 0; u < H2; u++) sum += h2_buf[u] * w[u * C];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_flat); free(h1_buf); free(h2_buf); free(logits);
    if (x) free(x);
    return 0;
}
```