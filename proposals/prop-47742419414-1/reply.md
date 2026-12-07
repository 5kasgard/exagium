```hypothesis
Family: label-embmlp — an embedding MLP with 32-dim character embeddings, one 256-unit ReLU hidden layer.
Why: 16-byte context is a sequence; one-hot linear models ignore character similarity and positional interactions.
Embeddings share statistics across the 65-char alphabet, and the hidden layer captures non-linear n-gram features
that fixed-order Kneser-Ney cannot. With ~150k parameters it fits in L2 cache, so inference should be faster than
label-gbdt while exceeding label-kn's 0.5157 dev accuracy. Failure: dev accuracy ≤ 0.51 or Ir/item > 130k.
```

```python
"""label-embmlp: embedding + one hidden ReLU layer for 16-byte next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
HIDDEN = 256
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x454D424D  # 'M','B','M','E' little-endian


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
    n, d = X.shape
    C = card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    # Embeddings for all 256 byte values (only 65 used, but safe)
    E = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    # Input to hidden: (d*EMB_DIM) -> HIDDEN
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * EMB_DIM)), (d * EMB_DIM, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    # Hidden to output
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward
            emb = E[xb]                     # (B, 16, 32)
            flat = emb.reshape(B, -1)       # (B, 512)
            h_pre = flat @ W1 + b1          # (B, 256)
            h = np.maximum(h_pre, 0)        # ReLU
            logits = h @ W2 + b2            # (B, 65)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                       # dL/dlogits

            # Backward
            dW2 = h.T @ probs + L2 * W2
            db2 = probs.sum(axis=0)
            dh = probs @ W2.T
            dh[h_pre <= 0] = 0.0             # ReLU grad
            dflat = dh @ W1.T
            dW1 = flat.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)

            # Embedding gradients: scatter-add
            dE = np.zeros_like(E)
            # dflat is (B, 512) -> (B, 16, 32)
            dflat_3d = dflat.reshape(B, d, EMB_DIM)
            for j in range(d):
                np.add.at(dE, xb[:, j], dflat_3d[:, j, :])
            dE += L2 * E

            grads = [dE, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, EMB_DIM, HIDDEN, C; then E, W1, b1, W2, b2 (all float32 LE)
    out = struct.pack("<5i", MAGIC, d, EMB_DIM, HIDDEN, C)
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte class index (0..64). */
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
    int d = hd[1], EMB_DIM = hd[2], HIDDEN = hd[3], C = hd[4];
    if (d != 16 || C != 65 || EMB_DIM != 32 || HIDDEN != 256) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 20L + 4L * (256L * EMB_DIM + (long)d * EMB_DIM * HIDDEN + HIDDEN + (long)HIDDEN * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + 256L * EMB_DIM;
    const float *b1 = W1 + (long)d * EMB_DIM * HIDDEN;
    const float *W2 = b1 + HIDDEN;
    const float *b2 = W2 + (long)HIDDEN * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * EMB_DIM);
    float *hidden = malloc(sizeof(float) * HIDDEN);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + flatten
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * EMB_DIM;
            memcpy(flat + j * EMB_DIM, e, sizeof(float) * EMB_DIM);
        }

        // Hidden layer: ReLU(flat * W1 + b1)
        for (int h = 0; h < HIDDEN; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * EMB_DIM; f++) sum += flat[f] * W1[(long)f * HIDDEN + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < HIDDEN; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```