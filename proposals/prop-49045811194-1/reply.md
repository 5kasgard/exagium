```hypothesis
Family label-mlp-shared: a small MLP with a single shared embedding matrix across all 16 context positions.
Sharing embeddings drastically reduces parameters (vs per-position tables) and forces the model to learn
position-invariant character representations, which acts as a strong regularizer on the tiny 24k training set.
The 16*D concatenated embeddings feed a ReLU hidden layer (H=64) then a 65-class softmax.
Expectation: beats label-kn's 0.5157 dev accuracy by learning distributed n-gram features; if dev accuracy
stays below 0.50 the shared-embedding bottleneck is too restrictive for this task.
```

```python
"""label-mlp-shared: shared-embedding MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: shared 256xD embedding -> concat 16 positions -> ReLU(H) -> linear(65).
Exported weights: magic 0x4D4C5053, d, D, H, C; then float32 arrays in order:
  emb[256][D], W1[16*D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

D = 32          # embedding dimension
H = 64          # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    # shared embedding
    emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    # first layer: (16*D) -> H
    W1 = (rng.normal(0, math.sqrt(2.0 / (16 * D)), (16 * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # output layer: H -> C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # embed
            e = emb[xb]                         # (B, 16, D)
            e = e.reshape(len(xb), 16 * D)      # (B, 16*D)
            # hidden
            h = e @ W1 + b1
            h = np.maximum(h, 0)
            # logits
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)                    # dL/dlogits
            # backprop
            dW2 = h.T @ probs + L2 * W2
            db2 = probs.sum(axis=0)
            dh = probs @ W2.T
            dh[h == 0] = 0                      # ReLU grad
            dW1 = e.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)
            # embedding gradient
            de = dh @ W1.T                       # (B, 16*D)
            de = de.reshape(len(xb), 16, D)
            demb = np.zeros_like(emb)
            np.add.at(demb, xb.ravel(), de.reshape(-1, D))
            demb += L2 * emb
            grads = [demb, dW1, db1, dW2, db2]

            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x4D4C5053  # 'MLPS'
    header = struct.pack("<5i", magic, d, D, H, C)
    blob = header
    for arr in params:
        blob += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-mlp-shared inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes. Output record = 1 byte (class index).
 * Weights format: magic(0x4D4C5053), d, D, H, C; then float32 arrays:
 *   emb[256][D], W1[16*D][H], b1[H], W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x4D4C5053) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (256L * D + 16L * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * D;
    const float *b1 = W1 + 16L * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* hidden = ReLU(concat(emb[xi[j]]) @ W1 + b1) */
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * D;
            const float *w = W1 + (long)j * D * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int u = 0; u < D; u++) sum += e[u] * w[(long)u * H + h];
                hidden[h] += sum;
            }
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```