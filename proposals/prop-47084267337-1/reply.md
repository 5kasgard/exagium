```hypothesis
A two-hidden-layer MLP with positional embeddings (summed) and hidden sizes 128/64 will capture higher-order character interactions better than Kneser-Ney on this 16-byte context task, while staying fast. If dev accuracy ≤0.5157, the architecture lacks sufficient capacity or inductive bias for this problem.
```
```python
import json, math, struct, sys

import numpy as np

# Architecture
E = 64          # embedding dimension per position
H1 = 128        # first hidden layer
H2 = 64         # second hidden layer
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x4D4C5032  # "MLP2" little-endian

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

    # Initialize parameters
    # Embeddings: (d, 256, E)
    T = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # Layer 1: E -> H1
    W1 = (rng.uniform(-1, 1, (E, H1)) * math.sqrt(6.0 / E)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # Layer 2: H1 -> H2
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # Output: H2 -> C
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (batch, d)
            yb = y[idx]          # (batch,)

            # Forward
            # h0 = sum_j T[j, xb[:, j], :]  -> (batch, E)
            h0 = np.zeros((len(idx), E), dtype=np.float32)
            for j in range(d):
                h0 += T[j, xb[:, j]]

            a1 = h0 @ W1 + b1                # (batch, H1)
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2                # (batch, H2)
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3            # (batch, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            dlogits = (probs / len(yb)).astype(np.float32)   # (batch, C)

            # Backward
            dW3 = h2.T @ dlogits
            db3 = dlogits.sum(0)

            dh2 = dlogits @ W3.T
            da2 = dh2 * (a2 > 0)
            dW2 = h1.T @ da2
            db2 = da2.sum(0)

            dh1 = da2 @ W2.T
            da1 = dh1 * (a1 > 0)
            dW1 = h0.T @ da1
            db1 = da1.sum(0)

            dh0 = da1 @ W1.T                 # (batch, E)

            # Embedding gradients
            dT = np.zeros_like(T)
            for j in range(d):
                # For each example in batch, add dh0[i] to dT[j, xb[i, j]]
                np.add.at(dT[j], xb[:, j], dh0)

            grads = [dT, dW1, db1, dW2, db2, dW3, db3]

            # L2 regularization
            grads[1] += L2 * W1
            grads[3] += L2 * W2
            grads[5] += L2 * W3

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Layout: magic, d, E, H1, H2, C; then T[d*256*E], W1[E*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]
    header = struct.pack("<5i", MAGIC, d, E, H1, H2, C)
    blob = (
        T.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + blob)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 24 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 24L + 4L * ((long)d * 256 * E + (long)E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T   = (const float *)(hd + 6);
    const float *W1  = T + (long)d * 256 * E;
    const float *b1  = W1 + (long)E * H1;
    const float *W2  = b1 + H1;
    const float *b2  = W2 + (long)H1 * H2;
    const float *W3  = b2 + H2;
    const float *b3  = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h0 = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h0 = sum_j T[j][xi[j]]
        for (int e = 0; e < E; e++) h0[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) h0[e] += t[e];
        }

        // h1 = relu(h0 @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += h0[e] * W1[(long)e * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // h2 = relu(h1 @ W2 + b2)
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```