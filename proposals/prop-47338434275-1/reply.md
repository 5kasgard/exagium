```hypothesis
Family: label-embed (positional embedding + small MLP). Each of the 16 context positions gets a 256×E embedding table; the 16 vectors are summed to form a context vector of size E, then passed through an optional ReLU hidden layer of size H and a linear output layer to 65 classes. This learns distributed representations of character n-grams with positional sensitivity, sharing parameters across positions via the sum, and should capture longer-range dependencies better than fixed-order Kneser-Ney. If dev accuracy ≤ 0.5157 the hypothesis fails.
```

```python
"""label-embed: positional embedding + optional one-hidden-layer MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x454D4244, d=16, E, H, C=65
  float32 emb[d*256*E]   (row-major: pos0_0..pos0_255, pos1_0.., ...)
  if H>0: float32 W1[E*H], b1[H], W2[H*C], b2[C]
  else:   float32 W[E*C], b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 64          # embedding size
H = 128         # hidden size (0 for linear)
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

    # Embeddings: (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)

    if H:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [emb, W, b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Forward: gather embeddings and sum over positions
            # xb: (bs, d) -> indices for each position
            # emb: (d, 256, E) -> we want (bs, E) = sum_{pos} emb[pos, xb[:,pos]]
            ctx = np.zeros((bs, E), dtype=np.float32)
            for pos in range(d):
                ctx += emb[pos, xb[:, pos]]   # (bs, E)

            if H:
                hidden = ctx @ W1 + b1
                hidden_relu = np.maximum(hidden, 0)
                logits = hidden_relu @ W2 + b2
            else:
                logits = ctx @ W + b

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs  # dL/dlogits

            # Backward
            if H:
                grad_W2 = hidden_relu.T @ probs + L2 * W2
                grad_b2 = probs.sum(axis=0)
                grad_hidden = probs @ W2.T
                grad_hidden[hidden <= 0] = 0.0
                grad_W1 = ctx.T @ grad_hidden + L2 * W1
                grad_b1 = grad_hidden.sum(axis=0)
                grad_ctx = grad_hidden @ W1.T
                grads = [np.zeros_like(emb), grad_W1, grad_b1, grad_W2, grad_b2]
                # Embedding gradients: scatter-add
                for pos in range(d):
                    np.add.at(grads[0][pos], xb[:, pos], grad_ctx)
            else:
                grad_W = ctx.T @ probs + L2 * W
                grad_b = probs.sum(axis=0)
                grad_ctx = probs @ W.T
                grads = [np.zeros_like(emb), grad_W, grad_b]
                for pos in range(d):
                    np.add.at(grads[0][pos], xb[:, pos], grad_ctx)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x454D4244  # 'EMBD'
    if H:
        total_floats = d * 256 * E + E * H + H + H * C + C
    else:
        total_floats = d * 256 * E + E * C + C
    expected_bytes = 4 * 5 + 4 * total_floats  # 5 int32 header + floats

    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", magic, d, E, H, C))
        f.write(emb.astype("<f4").tobytes())
        if H:
            f.write(W1.astype("<f4").tobytes())
            f.write(b1.astype("<f4").tobytes())
            f.write(W2.astype("<f4").tobytes())
            f.write(b2.astype("<f4").tobytes())
        else:
            f.write(W.astype("<f4").tobytes())
            f.write(b.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes. Output = 1 byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long emb_floats = (long)d * 256 * E;
    long extra_floats = H ? (long)E * H + H + (long)H * C + C : (long)E * C + C;
    if (nw != 20 + 4 * (emb_floats + extra_floats)) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_floats;
    const float *b1 = W1 + (H ? (long)E * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (long)H * C : 0);
    const float *W = W1, *b = b1; // aliases for linear case

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *ctx = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // ctx = sum_{pos} emb[pos, xi[pos]]
        for (int e = 0; e < E; e++) ctx[e] = 0.0f;
        for (int p = 0; p < d; p++) {
            const float *evec = emb + ((long)p * 256 + xi[p]) * E;
            for (int e = 0; e < E; e++) ctx[e] += evec[e];
        }

        if (H) {
            // hidden = ReLU(ctx @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int e = 0; e < E; e++) sum += ctx[e] * W1[(long)e * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = ctx @ W + b
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int e = 0; e < E; e++) sum += ctx[e] * W[(long)e * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```