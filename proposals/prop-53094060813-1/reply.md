```hypothesis
Family label-mlp2s: two-hidden-layer MLP (32, 16 units) with table-based first layer. 
Exploits spatial structure via deeper non-linearity while keeping inference fast (table lookup + two small dense layers). 
Should beat label-gbdt (0.9791) on optdigits; if dev accuracy < 0.978 or instr/item > 10k, the hypothesis fails.
```
```python
"""label-mlp2s: two-hidden-layer MLP with table-based first layer for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Export: magic 0x54424C32, d, H1, H2, C; float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys
import numpy as np

H1, H2 = 32, 16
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

    # per-feature encoding (all ordinal for optdigits)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    # Build design matrix Z: concatenate per-feature encodings
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape  # k = total encoded dimension (d for ordinal)

    # Initialize weights
    # Layer 1: k -> H1 (but we'll export as per-feature tables)
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # Layer 2: H1 -> H2
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # Layer 3: H2 -> C
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3

            # Backward
            g3 = softmax_grad(logits, yy)                 # (B, C)
            gh2 = g3 @ W3.T * (a2 > 0)                    # (B, H2)
            g2 = h1.T @ gh2 + L2 * W2                      # (H1, H2)
            gb2 = gh2.sum(0)                               # (H2,)
            gh1 = (gh2 @ W2.T) * (a1 > 0)                 # (B, H1)
            g1 = z.T @ gh1 + L2 * W1                       # (k, H1)
            gb1 = gh1.sum(0)                               # (H1,)
            g3_reg = g3 + L2 * W3                          # (H2, C) but W3 is (H2,C), g3 is (B,C) -> h2.T @ g3
            gW3 = h2.T @ g3 + L2 * W3
            gb3 = g3.sum(0)

            grads = [g1, gb1, g2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export per-feature tables for first layer: T[j][v][h1] = E_j[v] @ W1_segment
    # Since all features are ordinal with 1-dim encoding, W1 is (d, H1)
    # But handle general case: enc[j] is (256, k_j), W1 segment is (k_j, H1)
    T = []
    off = 0
    for j, E in enumerate(enc):
        kj = E.shape[1]
        T.append((E.astype(np.float32) @ W1[off:off + kj]).astype(np.float32))  # (256, H1)
        off += kj
    T = np.stack(T)  # (d, 256, H1)

    # Pack weights
    out = struct.pack("<5i", 0x54424C32, d, H1, H2, C)
    out += T.astype("<f4").tobytes()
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
/* label-mlp2s inference: ./infer weights.bin in.rec N
 * Two hidden layers (H1, H2) with ReLU, first layer via per-feature lookup tables.
 * Output: one byte class index per record (4-byte LE length + byte). */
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
    if (nw < 20 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || H1 < 1 || H2 < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected size: 20 + d*256*H1*4 + H1*4 + H1*H2*4 + H2*4 + H2*C*4 + C*4
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: table lookup
        for (int h = 0; h < H1; h++) acc1[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int h = 0; h < H1; h++) acc1[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H1; h++) if (acc1[h] < 0.0f) acc1[h] = 0.0f;

        // Layer 2: dense H1 -> H2
        for (int h = 0; h < H2; h++) acc2[h] = b2[h];
        for (int u = 0; u < H1; u++) {
            float hu = acc1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int h = 0; h < H2; h++) acc2[h] += hu * w[h];
        }
        // ReLU
        for (int h = 0; h < H2; h++) if (acc2[h] < 0.0f) acc2[h] = 0.0f;

        // Layer 3: dense H2 -> C
        for (int c = 0; c < C; c++) scores[c] = b3[c];
        for (int u = 0; u < H2; u++) {
            float hu = acc2[u];
            if (hu == 0.0f) continue;
            const float *w = W3 + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += hu * w[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```