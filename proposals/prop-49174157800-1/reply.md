```hypothesis
Family: label-embedmlp — a feedforward network with shared character embeddings and positional embeddings, one ReLU hidden layer.  
Why: The 16-byte context is short enough that a position-aware bag-of-embeddings can model high-order n-gram statistics while generalizing across similar characters via low-dimensional embeddings. This should capture the same local patterns as Kneser-Ney but with better smoothing on the tiny (24k) training set.  
Failure signal: If dev accuracy stays ≤0.5157, the task requires sequential recurrence (not just positional embeddings) to model long-range dependencies in 16 characters.
```

```python
"""label-embedmlp: character+positional embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dimension
H = 128         # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def relu(x):
    return np.maximum(x, 0, dtype=np.float32)


def softmax_cross_entropy_grad(logits, y):
    # logits: (batch, C), y: (batch,) int64
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    char_emb = rng.normal(0, 1/np.sqrt(256), (256, E)).astype(np.float32)
    pos_emb  = rng.normal(0, 1/np.sqrt(d),    (d, E)).astype(np.float32)
    W1 = rng.normal(0, np.sqrt(2/(d*E)), (d*E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, np.sqrt(2/H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [char_emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]
            batch = xb.shape[0]

            # forward
            emb = char_emb[xb] + pos_emb[None, :, :]          # (batch, d, E)
            flat = emb.reshape(batch, -1)                     # (batch, d*E)
            hidden = relu(flat @ W1 + b1)                     # (batch, H)
            logits = hidden @ W2 + b2                         # (batch, C)

            # loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)  # (batch, C)

            # backward
            dW2 = hidden.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dhidden = dlogits @ W2.T
            dhidden[hidden <= 0] = 0                          # ReLU grad
            dW1 = flat.T @ dhidden + L2 * W1
            db1 = dhidden.sum(axis=0)
            dflat = dhidden @ W1.T                            # (batch, d*E)
            demb = dflat.reshape(batch, d, E)                 # (batch, d, E)

            # embedding gradients
            dchar_emb = np.zeros_like(char_emb)
            dpos_emb  = np.zeros_like(pos_emb)
            for p in range(d):
                np.add.at(dchar_emb, xb[:, p], demb[:, p, :])
                dpos_emb[p] += demb[:, p, :].sum(axis=0)

            grads = [dchar_emb, dpos_emb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, E, H, C; then char_emb, pos_emb, W1, b1, W2, b2 (all float32 LE)
    magic = 0x454D424D  # "EMBM"
    header = struct.pack("<5i", magic, d, E, H, C)
    body = (char_emb.tobytes() + pos_emb.tobytes() +
            W1.tobytes() + b1.tobytes() +
            W2.tobytes() + b2.tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 +
        256L * E * 4 + d * E * 4 +
        (size_t)d * E * H * 4 + H * 4 +
        (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *char_emb = (const float *)(hd + 5);
    const float *pos_emb  = char_emb + 256 * E;
    const float *W1 = pos_emb + d * E;
    const float *b1 = W1 + (size_t)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc((size_t)d * E * sizeof(float));
    float *hidden = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* build concatenated embedding: char_emb[x[j]] + pos_emb[j] */
        for (int j = 0; j < d; j++) {
            const float *ce = char_emb + (size_t)xi[j] * E;
            const float *pe = pos_emb  + (size_t)j * E;
            float *out = emb + (size_t)j * E;
            for (int e = 0; e < E; e++) out[e] = ce[e] + pe[e];
        }

        /* hidden = ReLU(emb @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < d * E; m++) sum += emb[m] * W1[(size_t)m * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(hidden); free(logits);
    return 0;
}
```