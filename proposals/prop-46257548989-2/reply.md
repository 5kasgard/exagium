```hypothesis
Family: label-sharedemb (shared embeddings + one hidden ReLU layer).
Why: Sharing a single 256xE embedding across all 16 positions captures character similarities (e.g., letters vs punctuation) and drastically reduces parameters vs. per-position one-hot (45k vs 266k). A hidden layer of 64 ReLU units models interactions. Precomputing position-byte contributions keeps inference fast (16*H adds + H*C muls).
Failure: If validation accuracy on the tuning split does not exceed label-linear's 0.3375, or if inference cost exceeds label-linear by >2x.
```

```python
"""label-sharedemb: shared embeddings + 1 ReLU layer for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: int32 magic 0x53454D42, d, H, C, E; float32 emb[256][E], W1[d][E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 32          # embedding size
H = 64          # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 30
SAMPLES = 600000  # same as label-linear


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
    d = X.shape[1]          # 16
    C = card["classes"]     # 65
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (E * d)), (d, E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = emb[xb]                       # (B, d, E)
            # Reshape to (B, d*E)
            x_flat = x_emb.reshape(B, d * E)
            # Hidden pre-activation: (B, H)
            h_pre = x_flat @ W1.reshape(d * E, H) + b1
            h = np.maximum(h_pre, 0)              # ReLU
            # Logits: (B, C)
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # Backward
            # grad_W2 = h.T @ probs  (H, C)
            grad_W2 = h.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)

            # grad_h = probs @ W2.T  (B, H)
            grad_h = probs @ W2.T
            grad_h[h_pre <= 0] = 0.0   # ReLU derivative

            # grad_W1_flat = x_flat.T @ grad_h  (d*E, H)
            grad_W1_flat = x_flat.T @ grad_h + L2 * W1.reshape(d * E, H)
            grad_b1 = grad_h.sum(axis=0)

            # grad_emb: for each position j, accumulate grad from grad_W1_flat slice
            grad_emb = np.zeros_like(emb)
            grad_W1 = grad_W1_flat.reshape(d, E, H)
            for j in range(d):
                # xb[:, j] gives byte indices for position j (B,)
                # grad_h contributes to grad_W1[j] via x_emb[:, j] (B, E)
                # grad_emb[byte] += x_emb[:, j].T @ grad_h  (E, H) but we need per-byte
                # Instead, we can scatter-add using np.add.at
                np.add.at(grad_emb, xb[:, j], x_emb[:, j].T @ grad_h)
            # Add L2 regularization on embeddings? Not in original linear, but we can add small L2.
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # Precompute T for inference? We'll write raw parameters; infer.c will precompute T.
    magic = 0x53454D42  # "SEMB"
    out = struct.pack("<5i", magic, d, H, C, E)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sharedemb inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weights format: int32 magic 0x53454D42, d, H, C, E;
 * float32 emb[256][E], W1[d][E][H], b1[H], W2[H][C], b2[C].
 * At startup we precompute T[j][b] = emb[b] @ W1[j] (size H) for fast inference. */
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
    if (nw < 20 || hd[0] != 0x53454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (d != 16 || C < 1 || C > 256 || H < 1 || E < 1) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected weight size: 5*4 + 256*E*4 + d*E*H*4 + H*4 + H*C*4 + C*4
    long expected = 20L + 4L * (256L * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *emb = ptr; ptr += 256 * E;
    float *W1 = ptr; ptr += d * E * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * C;
    float *b2 = ptr;

    // Precompute T[j][b] = emb[b] dot W1[j]  -> size d * 256 * H
    float *T = malloc(sizeof(float) * (long)d * 256 * H);
    if (!T) { fprintf(stderr, "OOM T\n"); exit(3); }
    for (int j = 0; j < d; j++) {
        for (int b = 0; b < 256; b++) {
            float *Tjb = T + ((long)j * 256 + b) * H;
            const float *emb_b = emb + b * E;
            const float *W1_j = W1 + (long)j * E * H;
            for (int h = 0; h < H; h++) {
                float sum = 0.0f;
                for (int e = 0; e < E; e++) sum += emb_b[e] * W1_j[e * H + h];
                Tjb[h] = sum;
            }
        }
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    if (!acc || !scores) { fprintf(stderr, "OOM buffers\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc = b1
        memcpy(acc, b1, H * sizeof(float));
        // Add T[j][xi[j]]
        for (int j = 0; j < d; j++) {
            const float *Tjb = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += Tjb[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        // scores = acc @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += acc[h] * W2[(long)h * C + c];
            scores[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(T); free(acc); free(scores);
    return 0;
}
```