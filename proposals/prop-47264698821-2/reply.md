```hypothesis
Family: label-embsum (embedding sum + optional ReLU layer). Each of the 14 features gets a 256×D embedding; per-item embedding vectors are summed, then passed through a hidden ReLU layer of size H (or directly to output). This captures category similarities and non-linear interactions with far fewer parameters than one-hot linear, and should beat label-linear (0.8524) while staying faster than label-mlp16. Failure: if dev accuracy ≤ 0.8524 or inference cost exceeds label-mlp16.
```

```python
"""label-embsum: embedding sum + optional ReLU layer for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy.
Weights format: magic 0x454D4231 ('EMB1'), d, D, H, C; then float32 arrays:
  embeddings[d][256][D], then if H>0: W1[D][H], b1[H], W2[H][C], b2[C]
  else: W_out[D][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
D = 16          # embedding dimension per feature
H = 16          # hidden layer size (0 = linear)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x454D4231  # 'EMB1'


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

    # Initialize embeddings: (d, 256, D)
    scale = math.sqrt(6.0 / (256 + D))
    emb = rng.uniform(-scale, scale, (d, 256, D)).astype(np.float32)

    # Output layer parameters
    if H:
        W1 = rng.uniform(-math.sqrt(6.0 / D), math.sqrt(6.0 / D), (D, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.uniform(-math.sqrt(6.0 / H), math.sqrt(6.0 / H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W_out = rng.uniform(-math.sqrt(6.0 / D), math.sqrt(6.0 / D), (D, C)).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        params = [emb, W_out, b_out]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward: sum embeddings
            # emb_sum[b, k] = sum_j emb[j, xb[b, j], k]
            emb_sum = np.zeros((B, D), np.float32)
            for j in range(d):
                emb_sum += emb[j, xb[:, j]]

            if H:
                hidden = emb_sum @ W1 + b1
                hidden_relu = np.maximum(hidden, 0)
                logits = hidden_relu @ W2 + b2
            else:
                logits = emb_sum @ W_out + b_out

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # Backprop
            if H:
                grad_W2 = hidden_relu.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(axis=0)
                grad_hidden = grad_logits @ W2.T
                grad_hidden[hidden <= 0] = 0.0
                grad_W1 = emb_sum.T @ grad_hidden + L2 * W1
                grad_b1 = grad_hidden.sum(axis=0)
                grad_emb_sum = grad_hidden @ W1.T
            else:
                grad_W_out = emb_sum.T @ grad_logits + L2 * W_out
                grad_b_out = grad_logits.sum(axis=0)
                grad_emb_sum = grad_logits @ W_out.T

            # Gradient for embeddings: scatter-add per feature
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # For each sample, add grad_emb_sum[b] to grad_emb[j, xb[b, j]]
                np.add.at(grad_emb[j], xb[:, j], grad_emb_sum)
            grad_emb += L2 * emb

            # Collect gradients in same order as params
            if H:
                grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grads = [grad_emb, grad_W_out, grad_b_out]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, D, H, C
    header = struct.pack("<5i", MAGIC, d, D, H, C)
    # embeddings: d * 256 * D floats
    emb_bytes = emb.astype("<f4").tobytes()
    if H:
        rest = (W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
                W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    else:
        rest = W_out.astype("<f4").tobytes() + b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_bytes + rest)


if __name__ == "__main__":
    main()
```

```c
/* label-embsum inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14); output is one byte class index.
 * Weights format: magic 0x454D4231, int32 d, D, H, C;
 * float32 embeddings[d][256][D];
 * if H>0: float32 W1[D][H], b1[H], W2[H][C], b2[C]
 * else:   float32 W_out[D][C], b_out[C] */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256 || H < 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    long expected = 20L + 4L * ((long)d * 256 * D + (H ? (long)D * H + H + (long)H * C + C : (long)D * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1, *b1, *W2, *b2, *W_out, *b_out;
    if (H) {
        W1 = emb + (long)d * 256 * D;
        b1 = W1 + (long)D * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        W_out = emb + (long)d * 256 * D;
        b_out = W_out + (long)D * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum = malloc(sizeof(float) * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // sum embeddings
        for (int j = 0; j < D; j++) sum[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int k = 0; k < D; k++) sum[k] += e[k];
        }

        if (H) {
            // hidden = ReLU(sum @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float v = b1[h];
                for (int k = 0; k < D; k++) v += sum[k] * W1[(long)k * H + h];
                hidden[h] = v > 0.0f ? v : 0.0f;
            }
            // scores = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float v = b2[c];
                for (int h = 0; h < H; h++) v += hidden[h] * W2[(long)h * C + c];
                scores[c] = v;
            }
        } else {
            // scores = sum @ W_out + b_out
            for (int c = 0; c < C; c++) {
                float v = b_out[c];
                for (int k = 0; k < D; k++) v += sum[k] * W_out[(long)k * C + c];
                scores[c] = v;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum); free(hidden); free(scores);
    return 0;
}
```