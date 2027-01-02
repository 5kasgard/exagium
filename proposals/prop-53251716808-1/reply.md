```hypothesis
We propose a residual MLP (label-resmlp) with per-position byte embeddings summed into a vector, followed by two ReLU layers and a skip connection from the embedding sum to the output. This captures non-linear interactions across positions while retaining the speed of table lookups. The skip connection eases gradient flow and allows the model to mimic a linear baseline. If dev accuracy does not exceed 0.5157 (Kneser-Ney), the family fails.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on the tuning split, then fixed)
E = 64          # embedding size per position
H1 = 128        # first hidden layer size
H2 = 128        # second hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 16
    rng = np.random.default_rng(SEED)

    # Parameters
    # Embedding table: (d, 256, E)
    T = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # MLP weights
    W1 = rng.normal(0, math.sqrt(2.0 / E), size=(E, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H1), size=(H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / H2), size=(H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    W_skip = rng.normal(0, 0.01, size=(E, C)).astype(np.float32)

    params = [T, W1, b1, W2, b2, W3, b3, W_skip]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = len(yb)

            # Forward: embedding lookup and sum
            emb = T[np.arange(d)[:, None], xb.T]   # (d, B, E)
            emb = emb.transpose(1, 0, 2)           # (B, d, E)
            x = emb.sum(axis=1)                    # (B, E)

            h1 = x @ W1 + b1
            h1_relu = np.maximum(h1, 0)
            h2 = h1_relu @ W2 + b2
            h2_relu = np.maximum(h2, 0)
            logits = h2_relu @ W3 + b3 + x @ W_skip   # (B, C)

            # Cross-entropy loss
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()  # not used directly

            # Backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dW3 = h2_relu.T @ dlogits + L2 * W3
            db3 = dlogits.sum(axis=0)
            dW_skip = x.T @ dlogits + L2 * W_skip
            dh2_relu = dlogits @ W3.T
            dx_skip = dlogits @ W_skip.T

            dh2 = dh2_relu * (h2 > 0)
            dW2 = h1_relu.T @ dh2 + L2 * W2
            db2 = dh2.sum(axis=0)
            dh1_relu = dh2 @ W2.T

            dh1 = dh1_relu * (h1 > 0)
            dW1 = x.T @ dh1 + L2 * W1
            db1 = dh1.sum(axis=0)
            dx = dh1 @ W1.T + dx_skip

            dT = np.zeros_like(T)
            for j in range(d):
                np.add.at(dT[j], xb[:, j], dx)
            dT += L2 * T

            grads = [dT, dW1, db1, dW2, db2, dW3, db3, dW_skip]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x5245534D  # "RESM"
    out = struct.pack("<6i", magic, d, E, H1, H2, C)
    out += T.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    out += W_skip.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    if (nw < 24 || hd[0] != 0x5245534D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];

    long expected = 24 + 4L * (
        (long)d * 256 * E +
        (long)E * H1 + H1 +
        (long)H1 * H2 + H2 +
        (long)H2 * C + C +
        (long)E * C
    );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 6);
    const float *W1 = T + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;
    const float *W_skip = b3 + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int e = 0; e < E; e++) emb_sum[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) emb_sum[e] += t[e];
        }

        for (int u = 0;