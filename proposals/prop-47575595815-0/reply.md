```hypothesis
We propose a two-hidden-layer MLP (64-32-16-10) with ReLU activations, trained with Adam. This should capture more complex patterns than a single-layer MLP or linear model, potentially achieving >97% accuracy on optdigits while remaining fast at inference due to small layer sizes. If accuracy is below 96% or inference cost exceeds label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture
H1 = 32
H2 = 16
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
    C = card["classes"]
    d = X.shape[1]

    # Normalize each feature (ordinal z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)

    # He initialization for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0 / d), (d, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = Xn[idx], y[idx]
            m = x.shape[0]

            # Forward
            a1 = x @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            probs /= m
            grad_logits = probs.astype(np.float32)

            # Backward
            grad_W3 = h2.T @ grad_logits + L2 * W3
            grad_b3 = grad_logits.sum(axis=0)
            grad_h2 = grad_logits @ W3.T
            grad_a2 = grad_h2 * (a2 > 0)
            grad_W2 = h1.T @ grad_a2 + L2 * W2
            grad_b2 = grad_a2.sum(axis=0)
            grad_h1 = grad_a2 @ W2.T
            grad_a1 = grad_h1 * (a1 > 0)
            grad_W1 = x.T @ grad_a1 + L2 * W1
            grad_b1 = grad_a1.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d, H1, H2, C, then all arrays in row-major float32
    magic = 0x4D4C5032  # "MLP2"
    out = struct.pack("<5i", magic, d, H1, H2, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4D4C5032) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * ((long)d * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + (long)d * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: h1 = ReLU(x @ W1 + b1)
        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            for (int ii = 0; ii < d; ii++) sum += xi[ii] * W1[(long)ii * H1 + j];
            h1_buf[j] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: h2 = ReLU(h1 @ W2 + b2)
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int ii = 0; ii < H1; ii++) sum += h1_buf[ii] * W2[(long)ii * H2 + j];
            h2_buf[j] = sum > 0.0f ? sum : 0.0f;
        }

        // Output: logits = h2 @ W3 + b3
        for (int j = 0; j < C; j++) {
            float sum = b3[j];
            for (int ii = 0; ii < H2; ii++) sum += h2_buf[ii] * W3[(long)ii * C + j];
            logits[j] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```