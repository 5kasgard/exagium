```hypothesis
Family: label-semb (shared embedding MLP). Uses a single shared embedding table for all 16 positions (256x32), sums embeddings, then a 64-unit ReLU hidden layer, then 65-class output. Reduces parameters vs per-position tables, captures character similarity, and adds non-linearity. Should beat label-linear (0.3375) on dev accuracy; if it doesn't, the shared embedding may lose too much positional information for this task.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on the tuning split (last 20% of train.in)
SEED = 1
EMB_DIM = 32
HIDDEN_DIM = 64
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50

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
    d = card["input"]["bytes"]  # 16
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN_DIM), (HIDDEN_DIM, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            # Forward: sum embeddings over the 16 positions
            summed_emb = np.sum(emb[x_batch], axis=1)          # (B, E)
            hidden = summed_emb @ W1 + b1                       # (B, H)
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2                      # (B, C)

            # Softmax cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits = probs / len(y_batch)                  # (B, C)

            # Backprop
            grad_W2 = hidden_relu.T @ grad_logits + L2 * W2
            grad_b2 = np.sum(grad_logits, axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = summed_emb.T @ grad_hidden + L2 * W1
            grad_b1 = np.sum(grad_hidden, axis=0)
            grad_summed_emb = grad_hidden @ W1.T                # (B, E)

            # Gradient for shared embeddings
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb, x_batch[:, j], grad_summed_emb)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x53454D42  # "SEMB"
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN_DIM, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x53454D42) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + 4L * (256L * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * E;
    const float *b1 = W1 + (long)E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed_emb = malloc(sizeof(float) * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int e = 0; e < E; e++) summed_emb[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            for (int e_idx = 0; e_idx < E; e_idx++) summed_emb[e_idx] += e[e_idx];
        }

        for (int h = 0; h < H; h++) {
            float val = b1[h];
            for (int e = 0; e < E; e++) val += summed_emb[e] * W1[(long)e * H + h];
            hidden[h] = val > 0.0f ? val : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float val = b2[c];
            for (int h = 0; h < H; h++) val += hidden[h] * W2[(long)h * C + c];
            logits[c] = val;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```