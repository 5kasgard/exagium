```hypothesis
Family: label-embmlp (Embedding MLP). Each of the 14 input bytes indexes a per-feature embedding table (256 × k). The 14 embeddings are concatenated and fed to a one-hidden-layer ReLU MLP (H units) then a 2-class linear output. This replaces the linear model's sparse one-hot/z-score encoding with dense learned representations, capturing feature similarities and interactions at low inference cost (≈14k + 14kH + 2H FLOPs). With k=8, H=16 we target >0.86 dev accuracy at ~2000 FLOPs/item, beating label-linear (0.8524) and matching label-mlp16 (0.8591) more efficiently. Failure: dev accuracy ≤ 0.8524 or inference cost exceeds label-mlp16.
```

```python
"""label-embmlp: Embedding MLP for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-feature embedding tables (256 x k) -> concat (14*k) -> ReLU hidden (H) -> linear (2).
Exported weights.bin: magic 0x454D424D, d, k, H, C; float32 embeddings[d][256][k], W1[(d*k)][W], b1[W],
and if H>0: W2[H][C], b2[C] (W = H if H>0 else C)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8          # embedding dimension per feature
H = 16         # hidden units (0 = linear on concatenated embeddings)

MAGIC = 0x454D424D  # 'EMBM'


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
    d = X.shape[1]          # 14
    C = card["classes"]     # 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: list of d arrays (256, K)
    emb = [(rng.uniform(-1, 1, (256, K)) * math.sqrt(6.0 / (256 + K))).astype(np.float32) for _ in range(d)]

    # MLP weights
    DK = d * K
    W = H if H else C
    W1 = (rng.uniform(-1, 1, (DK, W)) * math.sqrt(6.0 / DK)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
        emb_params = emb
    else:
        params = [W1, b1]
        emb_params = emb

    # Adam state for all parameters (embeddings + MLP)
    all_params = emb_params + params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in all_params]
    t = 0

    def forward_batch(idx):
        # idx: batch indices
        x = X[idx]                 # (B, d)
        # Gather embeddings: (B, d, K) -> (B, d*K)
        z = np.empty((len(idx), DK), np.float32)
        for j in range(d):
            z[:, j*K:(j+1)*K] = emb[j][x[:, j]]
        if H:
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            return z, a, h, logits
        else:
            logits = z @ W1 + b1
            return z, logits

    def softmax_grad(logits, yy):
        # logits: (B, C), yy: (B,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            yy = y[idx]

            if H:
                z, a, h, logits = forward_batch(idx)
                g = softmax_grad(logits, yy)                 # (B, C)
                # Output layer grads
                gW2 = h.T @ g + L2 * W2
                gb2 = g.sum(axis=0)
                # Hidden layer grads
                gh = g @ W2.T
                gh[a <= 0] = 0.0
                gW1 = z.T @ gh + L2 * W1
                gb1 = gh.sum(axis=0)
                # Embedding grads: scatter gh @ W1.T back to embedding tables
                gz = gh @ W1.T                               # (B, d*K)
                grads = []
                for j in range(d):
                    gj = gz[:, j*K:(j+1)*K]                  # (B, K)
                    # Accumulate per embedding index
                    g_emb = np.zeros((256, K), np.float32)
                    np.add.at(g_emb, X[idx, j], gj)
                    g_emb += L2 * emb[j]
                    grads.append(g_emb)
                grads += [gW1, gb1, gW2, gb2]
            else:
                z, logits = forward_batch(idx)
                g = softmax_grad(logits, yy)
                gW1 = z.T @ g + L2 * W1
                gb1 = g.sum(axis=0)
                gz = g @ W1.T
                grads = []
                for j in range(d):
                    gj = gz[:, j*K:(j+1)*K]
                    g_emb = np.zeros((256, K), np.float32)
                    np.add.at(g_emb, X[idx, j], gj)
                    g_emb += L2 * emb[j]
                    grads.append(g_emb)
                grads += [gW1, gb1]

            t += 1
            for i, (p, gr) in enumerate(zip(all_params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # Header: magic, d, K, H, C
    out = struct.pack("<5i", MAGIC, d, K, H, C)
    # Embeddings: d * 256 * K floats
    for j in range(d):
        out += emb[j].astype("<f4").tobytes()
    # MLP
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (d=14). Output: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic(0x454D424D), d, K, H, C
 *   float32 embeddings[d][256][K]
 *   float32 W1[d*K][W], b1[W]   (W = H if H>0 else C)
 *   if H>0: float32 W2[H][C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    int W = H ? H : C;
    int DK = d * K;
    long expected = 20L + 4L * ((long)d * 256 * K + (long)DK * W + W + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * K;
    const float *b1 = W1 + (long)DK * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * DK);
    float *hidden = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * K;
            memcpy(z + j * K, e, K * sizeof(float));
        }

        if (H) {
            // Hidden layer: ReLU(z @ W1 + b1)
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int w = 0; w < DK; w++) sum += z[w] * W1[(long)w * H + u];
                hidden[u] = sum > 0.0f ? sum : 0.0f;
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + c];
                scores[c] = sum;
            }
        } else {
            // Linear on concatenated embeddings
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int w = 0; w < DK; w++) sum += z[w] * W1[(long)w * C + c];
                scores[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```