```hypothesis
Propose family "label-mlp2h": a two-hidden-layer MLP with per-pixel embeddings (E=32, H1=64, H2=32). The 8x8 ordinal pixels have spatial structure; a small MLP can capture non-linear interactions better than a linear model. If dev accuracy does not exceed label-linear's 0.9613 or is not competitive with label-mlp16's 0.9770, the extra parameters and compute are not justified.
```

```python
"""Two-hidden-layer MLP with per-pixel embeddings for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x4D4C5032, d, E, H1, H2, C
  float32 emb[d][256][E]
  float32 b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (no tuning)
E, H1, H2 = 32, 64, 32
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Xavier initialization
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (E, H1)) * math.sqrt(6.0 / E)).astype(np.float32); b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32); b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32); b3 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            # embedding sum: (batch, E)
            h = np.zeros((len(idx), E), np.float32)
            for j in range(d):
                h += emb[j, xb[:, j]]
            a1 = h @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = (probs / len(yb)).astype(np.float32)  # (batch, C)
            # backprop
            grad_W3 = h2.T @ grad_out + L2 * W3
            grad_b3 = grad_out.sum(axis=0)
            grad_h2 = grad_out @ W3.T
            grad_a2 = grad_h2 * (a2 > 0)
            grad_W2 = h1.T @ grad_a2 + L2 * W2
            grad_b2 = grad_a2.sum(axis=0)
            grad_h1 = grad_a2 @ W2.T
            grad_a1 = grad_h1 * (a1 > 0)
            grad_W1 = h.T @ grad_a1 + L2 * W1
            grad_b1 = grad_a1.sum(axis=0)
            grad_h = grad_a1 @ W1.T  # (batch, E)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_h)
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            # Adam update
            t = 0
            for p, g, (m, v) in zip(params, grads, state):
                t += 1
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    expected_size = 24 + 4 * (d * 256 * E + H1 + H1 * H2 + H2 + H2 * C + C)
    out = header + emb.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + \
          W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() + \
          W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    assert len(out) == expected_size, f"size mismatch {len(out)} != {expected_size}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP with per-pixel embeddings for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index. */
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
    if (nw < 24 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 24L + 4L * ((long)d * 256 * E + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *b1 = emb + (long)d * 256 * E;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding sum
        for (int e = 0; e < E; e++) h[e] = b1[e];  // reuse b1 as initial zero? Wait b1 is bias for first hidden layer.
        // Actually we need to accumulate embeddings into h, then add b1 after matmul? Let's follow train.py:
        // h = sum_j emb[j, xi[j]]; then a1 = h @ W1 + b1.
        // So we should initialize h to zero, then add embeddings, then compute a1.
        // But we allocated h of size E. We'll use a separate array for a1.
        // Let's fix: we have h (embedding sum), then a1 = h @ W1 + b1.
        // We'll use h1 for a1 (size H1), h2 for a2 (size H2).
        // So we need to zero h, then accumulate.
        memset(h, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) h[e] += e[e];
        }
        // first hidden layer
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += h[e] * W1[(long)e * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;  // ReLU
        }
        // second hidden layer
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```