```hypothesis
Family: label-embed-mlp (positional byte embeddings + one ReLU hidden layer).
Why: The task is next-character prediction from 16-byte context. A linear model on one-hot bytes (label-linear) ignores character similarities and position-specific patterns. Learned embeddings capture semantic similarity between characters (e.g., 'a' and 'e' nearby) and position importance, while a hidden ReLU layer adds non-linear context mixing. This should exceed label-linear's 33.75% accuracy with moderate CPU cost (embedding lookup + two small matvecs).
Failure signal: If dev accuracy ≤ 0.34 or inference cost > 2× label-linear, the architecture is not justified.
```

```python
"""label-embed-mlp: positional byte embeddings summed, one ReLU hidden layer, linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x4D42454C, d, emb_dim, hidden, classes
  float32 emb[d][256][emb_dim]
  float32 W1[emb_dim][hidden], b1[hidden]
  float32 W2[hidden][classes], b2[classes]"""
import json, math, struct, sys

import numpy as np

EMB_DIM, HIDDEN = 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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

    # parameters
    emb = (rng.normal(0, 0.01, (d, 256, EMB_DIM))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # forward
            # sum embeddings: (bs, EMB_DIM)
            h = np.zeros((bs, EMB_DIM), np.float32)
            for j in range(d):
                h += emb[j, xb[:, j]]
            a1 = h @ W1 + b1
            h1 = np.maximum(a1, 0)
            logits = h1 @ W2 + b2

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # backward
            grad_W2 = h1.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)
            grad_h1 = probs @ W2.T
            grad_h1[a1 <= 0] = 0.0
            grad_W1 = h.T @ grad_h1 + L2 * W1
            grad_b1 = grad_h1.sum(axis=0)
            grad_h = grad_h1 @ W1.T
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_h)

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x4D42454C  # "LEMB"
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class index.
 * Weights layout (little-endian):
 *   int32 magic=0x4D42454C, d, emb_dim, hidden, classes
 *   float32 emb[d][256][emb_dim]
 *   float32 W1[emb_dim][hidden], b1[hidden]
 *   float32 W2[hidden][classes], b2[classes] */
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
    if (nw < 20 || hd[0] != 0x4D42454C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], hidden = hd[3], C = hd[4];
    if (d < 1 || d > 256 || emb_dim < 1 || hidden < 1 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t exp = 20 +
        (size_t)d * 256 * emb_dim * 4 +
        (size_t)emb_dim * hidden * 4 + hidden * 4 +
        (size_t)hidden * C * 4 + C * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (size_t)d * 256 * emb_dim;
    const float *b1 = W1 + (size_t)emb_dim * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (size_t)hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * emb_dim);
    float *h1 = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, sizeof(float) * emb_dim);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * emb_dim;
            for (int v = 0; v < emb_dim; v++) h[v] += e[v];
        }

        for (int u = 0; u < hidden; u++) {
            float sum = b1[u];
            for (int v = 0; v < emb_dim; v++) sum += h[v] * W1[v * hidden + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < hidden; u++) sum += h1[u] * W2[u * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```