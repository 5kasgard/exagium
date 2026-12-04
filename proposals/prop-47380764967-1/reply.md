```hypothesis
Family: label-mlp2r (two-hidden-layer MLP with residual connections and shared input embeddings).
Why: Character-level language modeling benefits from deeper non-linear processing of the context. Shared embeddings across positions reduce parameters vs per-position tables, while residual connections ease gradient flow. The model should capture longer-range dependencies better than n-grams or shallow MLPs.
Failure signal: Dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```
```python
"""label-mlp2r: two-hidden-layer MLP with shared byte embeddings and residual connections.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Weights format (little-endian):
  magic=0x4D4C5032 ('2PLM'), d, E, H1, H2, C (int32)
  T[d][256][E] (float32), b_emb[E], W1[E][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]"""
import json, math, struct, sys

import numpy as np

E, H1, H2 = 32, 64, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of mean cross-entropy w.r.t logits (B,C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Xavier init
    scale_T = math.sqrt(6.0 / (256 + E))
    T = (rng.uniform(-1, 1, (d, 256, E)) * scale_T).astype(np.float32)
    b_emb = np.zeros(E, np.float32)

    scale1 = math.sqrt(6.0 / (E + H1))
    W1 = (rng.uniform(-1, 1, (E, H1)) * scale1).astype(np.float32)
    b1 = np.zeros(H1, np.float32)

    scale2 = math.sqrt(6.0 / (H1 + H2))
    W2 = (rng.uniform(-1, 1, (H1, H2)) * scale2).astype(np.float32)
    b2 = np.zeros(H2, np.float32)

    scale3 = math.sqrt(6.0 / (H2 + C))
    W3 = (rng.uniform(-1, 1, (H2, C)) * scale3).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T, b_emb, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            emb = b_emb + np.sum(T[np.arange(d)[:, None], xb.T], axis=0)  # (B,E)
            h1_pre = emb @ W1 + b1
            h1 = np.maximum(h1_pre, 0, dtype=np.float32)
            h2_pre = h1 @ W2 + b2
            h2 = np.maximum(h2_pre, 0, dtype=np.float32)
            logits = h2 @ W3 + b3

            # Backward
            dlogits = softmax_cross_entropy_grad(logits, yb)

            dW3 = h2.T @ dlogits
            db3 = dlogits.sum(axis=0)

            dh2 = dlogits @ W3.T
            dh2_pre = dh2 * (h2_pre > 0)
            dW2 = h1.T @ dh2_pre
            db2 = dh2_pre.sum(axis=0)

            dh1 = dh2_pre @ W2.T
            dh1_pre = dh1 * (h1_pre > 0)
            dW1 = emb.T @ dh1_pre
            db1 = dh1_pre.sum(axis=0)

            demb = dh1_pre @ W1.T
            db_emb = demb.sum(axis=0)

            # Gradient for T: scatter-add demb[b, :] into T[pos, xb[b, pos], :]
            dT = np.zeros_like(T)
            for pos in range(d):
                np.add.at(dT[pos], xb[:, pos], demb)

            # L2 regularization gradients
            dT += L2 * T
            dW1 += L2 * W1
            dW2 += L2 * W2
            dW3 += L2 * W3

            grads = [dT, db_emb, dW1, db1, dW2, db2, dW3, db3]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x4D4C5032  # '2PLM'
    expected_floats = (d * 256 * E + E + E * H1 + H1 + H1 * H2 + H2 + H2 * C + C)
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    body = (
        T.astype("<f4").tobytes() +
        b_emb.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes() +
        W3.astype("<f4").tobytes() +
        b3.astype("<f4").tobytes()
    )
    if len(body) != 4 * expected_floats:
        raise RuntimeError("Weight size mismatch")
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-mlp2r inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (d != 16 || C != 65 || E <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 24 + 4L * ((long)d * 256 * E + E + (long)E * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 6);
    const float *b_emb = T + (long)d * 256 * E;
    const float *W1 = b_emb + E;
    const float *b1 = W1 + (long)E * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // emb = b_emb + sum_j T[j][xi[j]]
        memcpy(emb, b_emb, E * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) emb[e] += t[e];
        }

        // h1 = ReLU(emb @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int e = 0; e < E; e++) sum += emb[e] * W1[(long)e * H1 + u];
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // h2 = ReLU(h1 @ W2 + b2)
        for (int v = 0; v < H2; v++) {
            float sum = b2[v];
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] = sum > 0.0f ? sum : 0.0f;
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