```hypothesis
Family: label-tpool (Temporal Pooling with Shared MLP). A per-position z-score normalization feeds a
shared 2-layer ReLU MLP (scalar→H→H) applied independently at each of the 64 time steps; global max
pooling over time yields an H-dim summary classified by a linear layer. Anomalies are local events
(spike, level shift, frequency change) so max pooling over non-linear temporal features should
capture them better than a linear model. The model has ~500 params (H=16), trains in seconds, and
infers in ~20k FLOPs. Failure mode: if anomalies require long-range context, max pooling loses it.
```
```python
import json, math, struct, sys

import numpy as np

H = 16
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

    # Per-position z-score normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # Shared MLP: scalar -> H -> H (ReLU both layers)
    W1 = (rng.uniform(-1, 1, H) * math.sqrt(6.0 / 1)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(H, np.float32)

    # Classifier: H -> C
    W3 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward: shared MLP per position
            # x: (B, d) -> reshape to (B*d,) for vectorized MLP
            xf = x.reshape(-1)   # (B*d,)
            # Layer 1
            a1 = xf[:, None] * W1[None, :] + b1[None, :]  # (B*d, H)
            h1 = np.maximum(a1, 0)
            # Layer 2
            a2 = h1 @ W2 + b2  # (B*d, H)
            h2 = np.maximum(a2, 0)
            # Reshape back to (B, d, H)
            h2 = h2.reshape(B, d, H)
            # Global max pooling over time (axis=1)
            pooled = h2.max(axis=1)  # (B, H)
            # Classifier
            logits = pooled @ W3 + b3  # (B, C)
            g = softmax_grad(logits, yy)  # (B, C)

            # Backward
            # Classifier grads
            gW3 = pooled.T @ g  # (H, C)
            gb3 = g.sum(axis=0)  # (C,)
            gpooled = g @ W3.T  # (B, H)

            # Max pooling backward: gradient only to max positions
            # h2: (B, d, H), pooled: (B, H)
            # For each (b, h), find argmax over d
            max_pos = h2.argmax(axis=1)  # (B, H)
            gh2 = np.zeros_like(h2)
            for b in range(B):
                for h in range(H):
                    gh2[b, max_pos[b, h], h] = gpooled[b, h]

            # MLP layer 2 backward
            ga2 = gh2 * (a2.reshape(B, d, H) > 0)  # (B, d, H)
            ga2_flat = ga2.reshape(-1, H)  # (B*d, H)
            h1_flat = h1  # (B*d, H)
            gW2 = h1_flat.T @ ga2_flat + L2 * W2  # (H, H)
            gb2 = ga2_flat.sum(axis=0)  # (H,)
            gh1 = ga2_flat @ W2.T  # (B*d, H)

            # MLP layer 1 backward
            ga1 = gh1 * (a1 > 0)  # (B*d, H)
            xf_col = xf[:, None]  # (B*d, 1)
            gW1 = (xf_col * ga1).sum(axis=0) + L2 * W1  # (H,)
            gb1 = ga1.sum(axis=0)  # (H,)
            # No need to backprop to input (xf)

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x54504F4C ("TPOL" for Temporal POoL)
    out = struct.pack("<4i", 0x54504F4C, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54504F4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: 16 + 4*(d + d + H + H + H*H + H + H*C + C)
    long expected = 16 + 4L * (2L*d + 2L*H + 1L*H*H + 1L*H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W1 = p; p += H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += 1L * H * H;
    const float *b2 = p; p += H;
    const float *W3 = p; p += 1L * H * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H);
    float *h2 = malloc(sizeof(float) * H);
    float *pooled = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize pooled to -inf
        for (int h = 0; h < H; h++) pooled[h] = -INFINITY;

        for (int j = 0; j < d; j++) {
            // Normalize
            float xn = (xi[j] - mu[j]) / sd[j];
            // Layer 1: scalar -> H
            for (int h = 0; h < H; h++) {
                float a = xn * W1[h] + b1[h];
                h1[h] = a > 0.0f ? a : 0.0f;
            }
            // Layer 2: H -> H
            for (int h = 0; h < H; h++) {
                float a = b2[h];
                for (int u = 0; u < H; u++) a += h1[u] * W2[(long)u * H + h];
                h2[h] = a > 0.0f ? a : 0.0f;
            }
            // Max pooling over time
            for (int h = 0; h < H; h++) if (h2[h] > pooled[h]) pooled[h] = h2[h];
        }

        // Classifier: H -> C
        for (int c = 0; c < C; c++) {
            float s = b3[c];
            for (int h = 0; h < H; h++) s += pooled[h] * W3[(long)h * C + c];
            logits[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```