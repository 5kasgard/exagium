```hypothesis
Family: label-emb (per-position byte embeddings + one ReLU hidden layer).
Why: The linear model ignores interactions between context positions. Embeddings capture shared structure across bytes and positions, and a hidden layer models non-linear combinations. With D=16, H=128 the model has ~45k parameters (smaller than linear's 266k) and should generalize better on this character-level task.
Failure: If dev accuracy does not exceed label-linear's 0.3375, the added non-linearity does not help for this context length.
```

```python
"""label-emb: per-position byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
D = 16          # embedding dimension
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embeddings = (rng.normal(0, 1.0/math.sqrt(D), (d, 256, D))).astype(np.float32)
    hidden_weights = (rng.normal(0, math.sqrt(2.0/D), (d, D, H))).astype(np.float32)
    hidden_bias = np.zeros(H, np.float32)
    output_weights = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    output_bias = np.zeros(C, np.float32)

    params = [embeddings, hidden_weights, hidden_bias, output_weights, output_bias]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward pass
            hidden_act = np.tile(hidden_bias, (b, 1))   # (b, H)
            embs = []
            for j in range(d):
                emb = embeddings[j, xb[:, j]]           # (b, D)
                embs.append(emb)
                hidden_act += emb @ hidden_weights[j]   # (b, H)
            hidden_relu = np.maximum(hidden_act, 0)
            logits = hidden_relu @ output_weights + output_bias   # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), yb] -= 1.0
            grad_logits /= b

            # Backward pass
            grad_output_weights = hidden_relu.T @ grad_logits          # (H, C)
            grad_output_bias = grad_logits.sum(axis=0)                 # (C,)
            grad_hidden_relu = grad_logits @ output_weights.T          # (b, H)
            grad_hidden_act = grad_hidden_relu * (hidden_act > 0)      # (b, H)
            grad_hidden_bias = grad_hidden_act.sum(axis=0)             # (H,)

            grad_hidden_weights = np.zeros_like(hidden_weights)
            grad_embeddings = np.zeros_like(embeddings)
            for j in range(d):
                emb = embs[j]                                          # (b, D)
                grad_hidden_weights[j] = emb.T @ grad_hidden_act       # (D, H)
                grad_emb = grad_hidden_act @ hidden_weights[j].T       # (b, D)
                np.add.at(grad_embeddings[j], xb[:, j], grad_emb)

            # L2 regularization
            grad_embeddings += L2 * embeddings
            grad_hidden_weights += L2 * hidden_weights
            grad_output_weights += L2 * output_weights

            grads = [grad_embeddings, grad_hidden_weights, grad_hidden_bias,
                     grad_output_weights, grad_output_bias]

            # Adam update
            t += 1
            for p, g, (m, v) in zip(params, grads, states):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x4C42454D  # "MEBL" in little-endian
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header
    out += embeddings.astype("<f4").tobytes()
    out += hidden_weights.astype("<f4").tobytes()
    out += hidden_bias.astype("<f4").tobytes()
    out += output_weights.astype("<f4").tobytes()
    out += output_bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte (class index). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C42454D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || D <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + 4L * d * 256 * D
        + 4L * d * D * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld != %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *h_w = emb + (long)d * 256 * D;
    const float *h_b = h_w + (long)d * D * H;
    const float *o_w = h_b + H;
    const float *o_b = o_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_act = malloc(sizeof(float) * H);
    float *out = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(h_act, h_b, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            const float *w = h_w + ((long)j * D) * H;
            for (int u = 0; u < D; u++) {
                float ev = e[u];
                const float *wu = w + (long)u * H;
                for (int h = 0; h < H; h++) h_act[h] += ev * wu[h];
            }
        }
        for (int h = 0; h < H; h++) if (h_act[h] < 0.0f) h_act[h] = 0.0f;

        memcpy(out, o_b, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float hv = h_act[h];
            const float *ow = o_w + (long)h * C;
            for (int c = 0; c < C; c++) out[c] += hv * ow[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out[c] > out[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```