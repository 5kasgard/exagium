```hypothesis
Propose label-emb-mlp: per-feature embeddings (dim=4) for all 14 columns (treating ordinal as categorical) followed by a single ReLU hidden layer (32 units) and a linear output. This captures pairwise feature interactions at low cost. Expect dev accuracy >0.855 (beating label-linear's 0.8524) with inference cost <1500 Ir/item. If accuracy ≤0.855 or cost ≥1500 Ir/item, the hypothesis fails.
```
```python
"""label-emb-mlp: embedding + one ReLU layer for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 4          # embedding dimension per feature
H = 32         # hidden layer size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 50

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
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: embeddings[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]
    emb = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    flat_params = [p.ravel() for p in params]
    state_m = [np.zeros_like(fp) for fp in flat_params]
    state_v = [np.zeros_like(fp) for fp in flat_params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward
            # Embedding lookup and concatenation
            emb_concat = np.zeros((bs, d * D), np.float32)
            for j in range(d):
                emb_concat[:, j*D:(j+1)*D] = emb[j, xb[:, j]]
            hidden = emb_concat @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # Backprop
            grad_W2 = hidden_relu.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_hidden = probs @ W2.T
            grad_hidden[hidden <= 0] = 0.0
            grad_W1 = emb_concat.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            grad_emb_concat = grad_hidden @ W1.T

            # Embedding gradients
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_emb_concat[:, j*D:(j+1)*D])

            grads_flat = [grad_emb.ravel(), grad_W1.ravel(), grad_b1.ravel(), grad_W2.ravel(), grad_b2.ravel()]

            # Adam update with L2 on weights (not biases/embeddings)
            t += 1
            for i, (fp, gp) in enumerate(zip(flat_params, grads_flat)):
                if i == 0:  # embeddings: no L2
                    gp = gp
                elif i == 1:  # W1
                    gp += L2 * fp
                elif i == 3:  # W2
                    gp += L2 * fp
                # biases (i=2,4) no L2
                state_m[i] = 0.9 * state_m[i] + 0.1 * gp
                state_v[i] = 0.999 * state_v[i] + 0.001 * gp * gp
                m_hat = state_m[i] / (1 - 0.9 ** t)
                v_hat = state_v[i] / (1 - 0.999 ** t)
                fp -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x454D424D ('EMBM'), d, D, H, C
    header = struct.pack("<5i", 0x454D424D, d, D, H, C)
    out = bytearray(header)
    for j in range(d):
        out += emb[j].astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0-255). Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || D <= 0 || H < 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    long expected = 20
        + 4L * d * 256 * D          // embeddings
        + 4L * d * D * H            // W1
        + 4L * H                    // b1
        + 4L * H * C                // W2
        + 4L * C;                   // b2
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(emb_concat + j * D, e, D * sizeof(float));
        }

        // Hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < d * D; m++) sum += emb_concat[m] * W1[m * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_concat);
    free(hidden);
    free(logits);
    return 0;
}
```