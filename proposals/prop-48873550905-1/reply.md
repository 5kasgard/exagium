```hypothesis
A position-specific embedding feedforward network (PSE-FFN) with a single hidden layer. Each of the 16 context positions gets its own 256×E embedding table; embeddings are concatenated and passed through a ReLU layer of size H then a 65-class output. This captures position-dependent n-gram statistics and non-linear interactions that Kneser-Ney cannot, while remaining fast at inference (two small matvecs per item). If dev accuracy ≤0.5157 or CPU cost >2× label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture hyper-parameters (tuned on last 20% of train.in)
E = 16          # embedding dimension per position
H = 64          # hidden layer size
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Position-specific embeddings: list of 16 arrays, each (256, E)
    emb = [(rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32) for _ in range(d)]
    # Hidden layer: (d*E, H)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = emb + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward
            # Embedding lookup: concatenate per-position embeddings
            # emb_concat shape (bs, d*E)
            emb_concat = np.empty((bs, d * E), dtype=np.float32)
            for pos in range(d):
                emb_concat[:, pos * E:(pos + 1) * E] = emb[pos][xb[:, pos]]

            h_pre = emb_concat @ W1 + b1          # (bs, H)
            h = np.maximum(h_pre, 0.0)            # ReLU
            logits = h @ W2 + b2                  # (bs, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # Backward
            # Output layer
            grad_W2 = h.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)

            # Hidden layer
            grad_h = probs @ W2.T                 # (bs, H)
            grad_h[h_pre <= 0] = 0.0              # ReLU derivative

            # First layer
            grad_W1 = emb_concat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            # Embeddings
            grad_emb = [np.zeros_like(e) for e in emb]
            for pos in range(d):
                slice_ = slice(pos * E, (pos + 1) * E)
                grad_emb[pos][xb[:, pos]] += grad_h[:, slice_]

            # Adam update
            grads = grad_emb + [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, H, C; then embeddings, W1, b1, W2, b2 (all float32 LE)
    out = struct.pack("<5i", 0x50534546, d, E, H, C)  # "PSEF"
    for e in emb:
        out += e.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* PSE-FFN inference: position-specific embedding feedforward network */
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
    if (nw < 20 || hd[0] != 0x50534546) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t emb_bytes = (size_t)d * 256 * E * sizeof(float);
    size_t W1_bytes  = (size_t)d * E * H * sizeof(float);
    size_t b1_bytes  = (size_t)H * sizeof(float);
    size_t W2_bytes  = (size_t)H * C * sizeof(float);
    size_t b2_bytes  = (size_t)C * sizeof(float);
    long expected = 20L + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += d * 256 * E;
    const float *W1  = p; p += d * E * H;
    const float *b1  = p; p += H;
    const float *W2  = p; p += H * C;
    const float *b2  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* concatenate embeddings */
        for (int pos_i = 0; pos_i < d; pos_i++) {
            const float *e = emb + (pos_i * 256 + xi[pos_i]) * E;
            memcpy(concat + pos_i * E, e, E * sizeof(float));
        }

        /* hidden = ReLU(concat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + h;           // W1 is (d*E) x H stored row-major? train.py: W1 shape (d*E, H)
            for (int j = 0; j < d * E; j++) sum += concat[j] * w[j * H];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(concat); free(hidden); free(logits);
    return 0;
}
```