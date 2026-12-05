```hypothesis
Family: label-factored (factorized embedding MLP). Shares a single byte embedding table (256×64) across all 16 context positions, with position-specific projections (16×128×64) feeding a ReLU hidden layer (H=128). Exports as composed lookup tables compatible with the fast table-family infer.c. Beats Kneser-Ney by learning distributed representations that generalize across positions and capture non-linear interactions via the hidden layer, while Kneser-Ney only uses explicit n-gram counts. Failure: dev accuracy ≤ 0.5157 (KN) or training diverges.
```
```python
"""Factorized embedding MLP for next-char prediction: shared byte embeddings + position-specific projections.
Exported as table family (compatible with label-linear infer.c)."""
import json, math, struct, sys

import numpy as np

E = 64       # embedding dimension
H = 128      # hidden size (W = H)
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
    d = card["input"]["bytes"]  # 16
    rng = np.random.default_rng(SEED)

    # Factorized parameters
    # Shared embedding: 256 x E
    Emb = (rng.normal(0, 1 / math.sqrt(E), (256, E))).astype(np.float32)
    # Position projections: d x H x E (each P_j is H x E)
    Proj = (rng.normal(0, math.sqrt(2.0 / E), (d, H, E))).astype(np.float32)
    # Hidden bias
    b1 = np.zeros(H, np.float32)
    # Output weights: H x C
    W2 = (rng.normal(0, 1 / math.sqrt(H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [Emb, Proj, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(yb)

            # Forward: acc = sum_j Emb[xb[:,j]] @ Proj[j].T + b1
            acc = np.zeros((B, H), np.float32)
            for j in range(d):
                acc += Emb[xb[:, j]] @ Proj[j].T
            acc += b1
            h = np.maximum(acc, 0)  # ReLU
            logits = h @ W2 + b2    # (B, C)

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backprop
            grad_W2 = h.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_acc = grad_h * (acc > 0)
            grad_b1 = grad_acc.sum(axis=0)

            grad_Proj = np.zeros_like(Proj)
            grad_Emb = np.zeros_like(Emb)

            for j in range(d):
                grad_Proj[j] = grad_acc.T @ Emb[xb[:, j]]
                g_emb_j = grad_acc @ Proj[j]
                np.add.at(grad_Emb, xb[:, j], g_emb_j)

            # L2 on weights (not biases)
            grad_Emb += L2 * Emb
            grad_Proj += L2 * Proj
            grad_W2 += L2 * W2

            grads = [grad_Emb, grad_Proj, grad_b1, grad_W2, grad_b2]

            # Adam update
            t = epoch * (n // BATCH) + (s // BATCH) + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Compose T tables: T[j][b] = Emb[b] @ Proj[j].T  -> (d, 256, H)
    T = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        T[j] = Emb @ Proj[j].T

    # Export in label-linear format: magic, d, H, C; T[d][256][H]; b1[H]; W2[H][C]; b2[C]
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```