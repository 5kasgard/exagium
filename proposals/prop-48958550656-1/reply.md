```hypothesis
Family: label-femb (factorized embedding MLP).  
Why: Character-level language modeling benefits from distributed representations that share statistical strength across positions and characters. A factorized embedding (shared character embedding + per-position scaling) captures positional n-gram statistics with far fewer parameters than a full n-gram table, while the MLP head models non-linear interactions. This should surpass Kneser-Ney (0.5157) by generalizing better on the small (24k) training set.  
Failure signal: Dev accuracy ≤ 0.5157 or inference cost > 2× label-linear (≈15k Ir/item).
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 16          # embedding dimension
H = 64          # hidden layer size
SEED = 1
LR = 1e-3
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
    # Build byte -> class index map (0..64)
    class_chars = card["class_chars"]
    byte_to_class = {ord(c): i for i, c in enumerate(class_chars)}
    C = card["classes"]  # 65
    d = card["input"]["bytes"]  # 16

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    # Map to class indices
    X = np.vectorize(byte_to_class.get)(X_bytes).astype(np.int32)
    y = np.vectorize(byte_to_class.get)(y_bytes).astype(np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    char_emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    pos_scale = rng.normal(1, 0.01, (d, E)).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0/E), (E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [char_emb, pos_scale, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            emb = char_emb[xb]                     # (B, 16, E)
            scaled = emb * pos_scale[None, :, :]   # (B, 16, E)
            h = scaled.sum(axis=1)                 # (B, E)
            a = h @ W1 + b1                        # (B, H)
            hidden = np.maximum(a, 0)              # ReLU
            logits = hidden @ W2 + b2              # (B, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                    # (B, C)

            # Backward
            dW2 = hidden.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dhidden = dlogits @ W2.T               # (B, H)
            dhidden[a <= 0] = 0
            dW1 = h.T @ dhidden + L2 * W1
            db1 = dhidden.sum(axis=0)
            dh = dhidden @ W1.T                    # (B, E)

            # Gradient for scaled embeddings (broadcast dh to each position)
            dscaled = dh[:, None, :]               # (B, 1, E)
            dembed = dscaled * pos_scale[None, :, :]  # (B, 16, E)

            # Accumulate char_emb gradients
            dchar_emb = np.zeros_like(char_emb)
            np.add.at(dchar_emb, xb, dembed)
            dchar_emb += L2 * char_emb

            # Gradient for pos_scale
            dpos_scale = (dembed * emb).sum(axis=0) + L2 * pos_scale

            grads = [dchar_emb, dpos_scale, dW1, db1, dW2, db2]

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
    # Format: magic, E, H, C, then float32 arrays in order:
    # char_emb[256*E], pos_scale[d*E], W1[E*H], b1[H], W2[H*C], b2[C]
    magic = 0x46454D42  # 'FEMB'
    header = struct.pack("<4i", magic, E, H, C)
    arrays = [
        char_emb.ravel(),
        pos_scale.ravel(),
        W1.ravel(),
        b1,
        W2.ravel(),
        b2
    ]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x46454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = 16;
    if (C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * (256L * E + d * E + E * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *char_emb = p; p += 256 * E;
    const float *pos_scale = p; p += d * E;
    const float *W1 = p; p += E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = sum_j char_emb[xi[j]] * pos_scale[j]
        memset(h, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *emb = char_emb + xi[j] * E;
            const float *scale = pos_scale + j * E;
            for (int e = 0; e < E; e++) h[e] += emb[e] * scale[e];
        }

        // hidden = ReLU(h @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += h[e] * W1[e * H + u];
            hidden[u] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[u * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```