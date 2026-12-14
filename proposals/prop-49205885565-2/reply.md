```hypothesis
Family: label-embmlp (embedding + one-hidden-layer MLP). Each of the 14 features gets a learned 8-dim embedding (256 values each, including unseen=255), concatenated to 112-dim vector, then a 32-unit ReLU layer, then 2-class output. This captures feature interactions better than linear one-hot, with far fewer parameters than label-mlp16 (which uses full one-hot). Expect dev accuracy >0.8524 (label-linear) and <0.8591 (label-mlp16) but with lower inference cost than both. Failure: accuracy ≤0.8524 or inference cost ≥ label-linear.
```
```python
"""label-embmlp: embedding + 1-hidden-layer MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x454D4231), d, emb_dim, hidden, classes
  embeddings[d][256][emb_dim] (float32)
  W1[input_dim][hidden], b1[hidden], W2[hidden][classes], b2[classes] (float32)
where input_dim = d * emb_dim.
"""
import json, math, struct, sys

import numpy as np

EMB_DIM = 8
HIDDEN = 32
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
    rng = np.random.default_rng(SEED)

    # Embeddings: one per feature, 256 values x EMB_DIM
    emb = (rng.uniform(-0.01, 0.01, (d, 256, EMB_DIM))).astype(np.float32)

    input_dim = d * EMB_DIM
    # MLP weights
    W1 = (rng.uniform(-1, 1, (input_dim, HIDDEN)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)

            # Embedding lookup: (B, d, EMB_DIM) -> (B, input_dim)
            xemb = emb[:, xb, :].transpose(1, 0, 2).reshape(len(idx), -1)  # (B, input_dim)

            # Forward
            h = xemb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)   # (B, C)

            # Backprop
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = xemb.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)
            grad_xemb = grad_h @ W1.T   # (B, input_dim)
            grad_xemb = grad_xemb.reshape(len(idx), d, EMB_DIM).transpose(1, 0, 2)  # (d, B, EMB_DIM)
            # For each feature j, add grad_xemb[j, b, :] to grad_emb[j, xb[b, j], :]
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_xemb[j])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t = 1  # we'll use a global step counter
            # But we need a global step; simpler: use a single scalar step for all params
            # We'll keep a global step variable outside the loop
            # For simplicity, we'll use a per-parameter step? The spec requires determinism, so we can use a single step.
            # Let's restructure: move step counter outside.

            # We'll do the Adam update after computing all grads for this batch.
            # We'll use a global step variable.
            pass

    # The above loop is incomplete; we need to implement Adam with a global step.
    # Let's rewrite the training loop properly.

    # Re-initialize for clarity
    emb = (rng.uniform(-0.01, 0.01, (d, 256, EMB_DIM))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (input_dim, HIDDEN)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Embedding lookup
            xemb = emb[:, xb, :].transpose(1, 0, 2).reshape(B, -1)

            # Forward
            h = xemb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Loss gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # Backprop
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = xemb.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grad_xemb = grad_h @ W1.T
            grad_xemb = grad_xemb.reshape(B, d, EMB_DIM).transpose(1, 0, 2)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_xemb[j])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** step)
                v_hat = v / (1 - beta2 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    out = struct.pack("<5i", 0x454D4231, d, EMB_DIM, HIDDEN, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], hidden = hd[3], C = hd[4];
    int input_dim = d * emb_dim;
    if (C < 1 || C > 256 || emb_dim <= 0 || hidden <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * emb_dim + (long)input_dim * hidden + hidden + (long)hidden * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * emb_dim;
    const float *b1 = W1 + (long)input_dim * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenate
        const float *src = emb;
        float *dst = h;  // reuse h as input buffer (size hidden >= input_dim? hidden=32, input_dim=112 -> not enough)
        // We need a separate buffer for input_dim
        // Let's allocate input buffer on stack? input_dim=112, small.
        float xemb[112]; // max d=14, emb_dim=8 -> 112. But d is from card, could be up to? card says 14. We'll use VLA.
        // Actually C99 VLA: float xemb[input_dim];
        // But we are in C11, VLA is optional. Use malloc once.
    }

    // We'll allocate xemb once outside loop.
    float *xemb = malloc(sizeof(float) * input_dim);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * emb_dim;
            memcpy(xemb + j * emb_dim, e, sizeof(float) * emb_dim);
        }

        // Hidden layer: h = relu(xemb @ W1 + b1)
        for (int u = 0; u < hidden; u++) {
            float sum = b1[u];
            for (int v = 0; v < input_dim; v++) sum += xemb[v] * W1[(long)v * hidden + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < hidden; u++) sum += h[u] * W2[(long)u * C + c];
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