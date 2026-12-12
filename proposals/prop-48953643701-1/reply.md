```hypothesis
Family: label-mlp3l — a three-layer MLP with position-specific embeddings. Each of the 16 context bytes is mapped via a learned 32-d embedding (16×65×32), concatenated to 512-d, then passed through two ReLU hidden layers (256, 128) to a 65-class output. This captures pairwise position interactions that n-gram backoff approximates, with more capacity than label-mlp16 (16 hidden units). Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100). If dev accuracy ≤0.5157, the family fails.
```

```python
"""label-mlp3l: three-layer MLP with position-specific embeddings for 16-byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  int32 magic=0x4D4C5033, d=16, E=32, H1=256, H2=128, C=65
  float32 embed[d][65][E]      (16*65*32 = 33280)
  float32 W1[d*E][H1]          (512*256 = 131072)
  float32 b1[H1]               (256)
  float32 W2[H1][H2]           (256*128 = 32768)
  float32 b2[H2]               (128)
  float32 W3[H2][C]            (128*65 = 8320)
  float32 b3[C]                (65)
Total floats = 33280+131072+256+32768+128+8320+65 = 205889  (~0.8 MB)"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
E = 32          # embedding dim per position
H1 = 256        # first hidden layer
H2 = 128        # second hidden layer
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
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embed: [d, 65, E]
    embed = (rng.normal(0, 0.01, (d, 65, E))).astype(np.float32)
    # W1: [d*E, H1], b1: [H1]
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # W2: [H1, H2], b2: [H2]
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # W3: [H2, C], b3: [C]
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2, W3, b3]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # [B, d]
            yb = y[idx]                # [B]
            B = len(yb)

            # ---- Forward ----
            # Embedding lookup: [B, d, E]
            emb = embed[:, xb.T, :].transpose(1, 0, 2)   # [B, d, E]
            h0 = emb.reshape(B, d * E)                   # [B, d*E]

            # Layer 1
            a1 = h0 @ W1 + b1                            # [B, H1]
            h1 = np.maximum(a1, 0)                       # ReLU

            # Layer 2
            a2 = h1 @ W2 + b2                            # [B, H2]
            h2 = np.maximum(a2, 0)                       # ReLU

            # Output
            logits = h2 @ W3 + b3                        # [B, C]

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_out = (probs / B).astype(np.float32)    # [B, C]

            # ---- Backward ----
            # Output layer
            gW3 = h2.T @ grad_out + L2 * W3              # [H2, C]
            gb3 = grad_out.sum(axis=0)                   # [C]
            grad_h2 = grad_out @ W3.T                    # [B, H2]

            # Layer 2 (ReLU)
            grad_a2 = grad_h2 * (a2 > 0)                 # [B, H2]
            gW2 = h1.T @ grad_a2 + L2 * W2               # [H1, H2]
            gb2 = grad_a2.sum(axis=0)                    # [H2]
            grad_h1 = grad_a2 @ W2.T                     # [B, H1]

            # Layer 1 (ReLU)
            grad_a1 = grad_h1 * (a1 > 0)                 # [B, H1]
            gW1 = h0.T @ grad_a1 + L2 * W1               # [d*E, H1]
            gb1 = grad_a1.sum(axis=0)                    # [H1]
            grad_h0 = grad_a1 @ W1.T                     # [B, d*E]

            # Embeddings
            grad_emb = grad_h0.reshape(B, d, E)          # [B, d, E]
            gembed = np.zeros_like(embed)                # [d, 65, E]
            # Scatter-add: for each position j, for each example i, add grad_emb[i, j] to gembed[j, xb[i, j]]
            for j in range(d):
                np.add.at(gembed[j], xb[:, j], grad_emb[:, j, :])

            grads = [gembed, gW1, gb1, gW2, gb2, gW3, gb3]

            # ---- Adam update ----
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Write weights ----
    magic = 0x4D4C5033  # 'MLP3'
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    # Flatten in order
    out = bytearray(header)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp3l inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64). */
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
    if (nw < 24 || hd[0] != 0x4D4C5033) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E != 32 || H1 != 256 || H2 != 128) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24
        + 4L * ( (long)d * 65 * E
                + (long)d * E * H1 + H1
                + (long)H1 * H2 + H2
                + (long)H2 * C + C );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += (long)d * 65 * E;
    const float *W1 = p; p += (long)d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h0 = malloc(sizeof(float) * d * E);
    float *a1 = malloc(sizeof(float) * H1);
    float *h1 = malloc(sizeof(float) * H1);
    float *a2 = malloc(sizeof(float) * H2);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* h0 = concatenated embeddings */
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 65 + xi[j]) * E;
            memcpy(h0 + j * E, e, E * sizeof(float));
        }

        /* Layer 1: a1 = h0 * W1 + b1, h1 = ReLU(a1) */
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += h0[v] * W1[(long)v * H1 + u];
            a1[u] = sum;
            h1[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* Layer 2: a2 = h1 * W2 + b2, h2 = ReLU(a2) */
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v * H2 + u];
            a2[u] = sum;
            h2[u] = sum > 0.0f ? sum : 0.0f;
        }

        /* Output: logits = h2 * W3 + b3 */
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h0); free(a1); free(h1); free(a2); free(h2); free(logits);
    return 0;
}
```