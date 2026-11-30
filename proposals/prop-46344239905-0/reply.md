```hypothesis
Family: label-embmlp – embedding MLP with one ReLU layer. Each of the 14 features (all 0–255) gets a learned 4-d embedding; embeddings are concatenated (56-d) and fed to an 8-unit ReLU layer, then 2-class output. The weights are exported as precomputed per-feature lookup tables (d×256×H) plus biases and second-layer weights, exactly matching the label-linear binary format so the same fast infer.c works. This captures non-linear feature interactions that linear models miss, while keeping inference at ~2k Ir/item (similar to label-mlp16 but with fewer parameters). Expect dev accuracy > 0.855; if accuracy ≤ 0.8524 (linear) the hypothesis fails.
```

```python
"""label-embmlp: embedding + one ReLU layer for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports weights in the label-linear binary format (magic, d, H, C, T[d][256][H], b1[H], W2[H][C], b2[C])."""
import json, math, struct, sys

import numpy as np

E = 4          # embedding dimension per feature
H = 8          # hidden units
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: list of (256, E) for each feature
    emb = [rng.normal(0, math.sqrt(6.0 / E), (256, E)).astype(np.float32) for _ in range(d)]
    # First layer: (d*E, H)
    W1 = rng.normal(0, math.sqrt(6.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Second layer: (H, C)
    W2 = rng.normal(0, math.sqrt(6.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state: for each param group, (m, v)
    state = []
    for p in params:
        if isinstance(p, list):
            state.append([(np.zeros_like(e), np.zeros_like(e)) for e in p])
        else:
            state.append((np.zeros_like(p), np.zeros_like(p)))

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Forward: build concatenated embeddings
            Z = np.empty((B, d * E), dtype=np.float32)
            for j in range(d):
                Z[:, j * E:(j + 1) * E] = emb[j][xb[:, j]]
            a = Z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)

            # Gradients for W2, b2
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)

            # Backprop to h
            dh = dlogits @ W2.T
            dh[a <= 0] = 0

            # Gradients for W1, b1
            dW1 = Z.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)

            # Gradient for concatenated embeddings
            dZ = dh @ W1.T

            # Accumulate embedding gradients
            demb = [np.zeros_like(e) for e in emb]
            for j in range(d):
                np.add.at(demb[j], xb[:, j], dZ[:, j * E:(j + 1) * E])
            demb = [de + L2 * e for de, e in zip(demb, emb)]

            # Adam updates
            t += 1
            # Embeddings
            for j in range(d):
                m, v = state[0][j]
                g = demb[j]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                emb[j] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # W1
            m, v = state[1]
            m *= 0.9; m += 0.1 * dW1
            v *= 0.999; v += 0.001 * dW1 * dW1
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W1 -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # b1
            m, v = state[2]
            m *= 0.9; m += 0.1 * db1
            v *= 0.999; v += 0.001 * db1 * db1
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            b1 -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # W2
            m, v = state[3]
            m *= 0.9; m += 0.1 * dW2
            v *= 0.999; v += 0.001 * dW2 * dW2
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W2 -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # b2
            m, v = state[4]
            m *= 0.9; m += 0.1 * db2
            v *= 0.999; v += 0.001 * db2 * db2
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            b2 -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: compute T[j] = emb[j] @ W1[j*E:(j+1)*E]  (256 x H)
    T = np.empty((d, 256, H), dtype=np.float32)
    for j in range(d):
        T[j] = emb[j] @ W1[j * E:(j + 1) * E]

    # Pack: magic, d, H, C (int32 little-endian)
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference – identical binary format to label-linear.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```