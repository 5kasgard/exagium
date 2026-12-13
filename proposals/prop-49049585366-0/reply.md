```hypothesis
A tiny MLP with 8 hidden units and per-pixel lookup tables for the first layer captures local pixel interactions that the linear model misses. The first layer uses the same ordinal z-scoring as label-linear but projects to 8 ReLU units via precomputed tables (64 pixels × 256 values × 8 units = 131k floats). Inference: 64×8 adds + 8 ReLUs + 8×10 mult-adds. Expect ~97% dev accuracy at ~6000 Ir/item (~20% over linear). Fails if accuracy ≤96.2% or cost ≥8000 Ir/item.
```
```python
"""label-tinymlp: Tiny MLP (8 hidden units) with per-pixel lookup tables for 8x8 digit recognition.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: int32 magic 0x544D4C31, d, H, C; float32 T1[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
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

    # Per-pixel ordinal encoding (z-score)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd).astype(np.float32))  # (256,)

    # Z is (n, d) - encoded inputs
    Z = np.column_stack([E[X[:, j]] for j, E in enumerate(enc)]).astype(np.float32)
    n, k = Z.shape  # k == d

    # Initialize weights: W1 (d, H), b1 (H), W2 (H, C), b2 (C)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]  # z: (B, d), yy: (B,)

            # Forward
            h_pre = z @ W1 + b1          # (B, H)
            h = np.maximum(h_pre, 0)     # ReLU
            logits = h @ W2 + b2         # (B, C)

            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Backprop
            gh = g @ W2.T                  # (B, H)
            gh[h_pre <= 0] = 0.0           # ReLU gradient

            grad_W2 = h.T @ g + L2 * W2    # (H, C)
            grad_b2 = g.sum(0)             # (C,)
            grad_W1 = z.T @ gh + L2 * W1   # (d, H)
            grad_b1 = gh.sum(0)            # (H,)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build per-pixel lookup tables T1[j][v][h] = enc[j][v] * W1[j, h]
    # T1 shape: (d, 256, H)
    T1 = np.empty((d, 256, H), dtype=np.float32)
    for j in range(d):
        T1[j] = enc[j][:, None] * W1[j, :]  # (256, 1) * (1, H) -> (256, H)

    # Pack weights: magic, d, H, C; T1 (d*256*H), b1 (H), W2 (H*C), b2 (C)
    magic = 0x544D4C31  # 'TML1'
    out = struct.pack("<4i", magic, d, H, C)
    out += T1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tinymlp: ./infer weights.bin in.rec N
 * Tiny MLP with 8 hidden units, per-pixel lookup tables for first layer.
 * Input: d bytes (64 for optdigits). Output: 1 byte class (0-9). */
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
    if (nw < 16 || hd[0] != 0x544D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1 || H > 256 || d < 1 || d > 1024) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 4);                    // [d][256][H]
    const float *b1 = T1 + (long)d * 256 * H;                     // [H]
    const float *W2 = b1 + H;                                     // [H][C]
    const float *b2 = W2 + (long)H * C;                           // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Hidden layer: h = ReLU(sum_j T1[j][xi[j]] + b1)
        for (int u = 0; u < H; u++) h[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) h[u] += t[u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;

        // Output layer: s = h @ W2 + b2
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += hu * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```