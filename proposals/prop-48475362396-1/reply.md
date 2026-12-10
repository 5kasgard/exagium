```hypothesis
Family: label-embmlp2 — a two-hidden-layer MLP on summed position-specific byte embeddings.
Why: The task is 16-byte context next-char prediction (65 classes). Kneser-Ney (label-kn) is a strong n-gram baseline but cannot generalize across contexts. The existing table family (label-mlp16) uses only one ReLU layer on summed embeddings; adding a second hidden layer lets the model compose features non-linearly while keeping inference fast (small dense matvecs). Position-specific embeddings preserve order information.
Failure signal: If dev accuracy ≤ 0.52 (not beating label-kn's 0.5157) the extra depth does not help enough for this data scale.
```
```python
"""label-embmlp2: two-hidden-layer MLP on summed position-specific embeddings.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: 16 positions × 256 bytes → embed E=64 → sum → ReLU(H1=128) → ReLU(H2=64) → linear(65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(50, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

E, H1, H2 = 64, 128, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]          # 24000

    rng = np.random.default_rng(SEED)

    # Xavier/He init
    emb = (rng.normal(0, math.sqrt(2.0 / 256), (d, 256, E))).astype(np.float32)   # (d, 256, E)
    W1 = (rng.normal(0, math.sqrt(2.0 / E), (E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # forward
            h0 = np.zeros((B, E), np.float32)
            for j in range(d):
                h0 += emb[j, xb[:, j]]          # (B, E)
            h1 = np.maximum(h0 @ W1 + b1, 0)    # (B, H1)
            h2 = np.maximum(h1 @ W2 + b2, 0)    # (B, H2)
            logits = h2 @ W3 + b3               # (B, C)

            # loss gradient
            g3 = softmax_cross_entropy_grad(logits, yb)          # (B, C)

            # backward
            grad_W3 = h2.T @ g3 + L2 * W3
            grad_b3 = g3.sum(0)

            g2 = g3 @ W3.T * (h2 > 0)
            grad_W2 = h1.T @ g2 + L2 * W2
            grad_b2 = g2.sum(0)

            g1 = g2 @ W2.T * (h1 > 0)
            grad_W1 = h0.T @ g1 + L2 * W1
            grad_b1 = g1.sum(0)

            # embedding gradients
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # g1 is (B, E), we need to scatter-add to grad_emb[j, xb[:, j]]
                np.add.at(grad_emb[j], xb[:, j], g1)

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # magic 0x454D4232 ('EMB2'), d, E, H1, H2, C
    header = struct.pack("<6i", 0x454D4232, d, E, H1, H2, C)
    # order: emb[d][256][E], W1[E][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]
    body = (emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-embmlp2 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format (little-endian):
 *   int32 magic=0x454D4232, d, E, H1, H2, C
 *   float32 emb[d][256][E], W1[E][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C] */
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
    if (nw < 24 || hd[0] != 0x454D4232) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    long expected = 24L + 4L * ((long)d * 256 * E + (long)E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h0 = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h0 = sum_j emb[j][xi[j]]
        memset(h0, 0, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int eidx = 0; eidx < E; eidx++) h0[eidx] += e[eidx];
        }

        // h1 = ReLU(h0 @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int eidx = 0; eidx < E; eidx++) sum += h0[eidx] * W1[(long)eidx * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }

        // h2 = ReLU(h1 @ W2 + b2)
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0 ? sum : 0;
        }

        // logits = h2 @ W3 + b3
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