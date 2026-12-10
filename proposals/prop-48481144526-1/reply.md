```hypothesis
Propose label-semb: a shared-embedding feedforward network. Each of the 256 byte values gets a single learned vector (size E) shared across all 16 context positions. The 16 embeddings are concatenated (16*E) and passed through one ReLU hidden layer (size H) to the 65-class output. This captures cross-position character similarities (e.g., vowels cluster together) that per-position one-hot tables miss, while staying extremely fast at inference (two small matvecs). If dev accuracy ≤ 0.5157 (the Kneser-Ney baseline), the hypothesis fails.
```
```python
"""label-semb: shared-embedding MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embedding[256, E] -> concat 16 positions -> ReLU(H) -> linear(65).
Adam lr=1e-3, L2=1e-4, batch=64, samples=600k, max_epochs=100.
Weights format (little-endian):
  magic 0x53454D42, d, E, H, C (int32)
  embedding[256*E] (float32)
  W1[d*E, H] (float32), b1[H] (float32)
  W2[H, C] (float32), b2[C] (float32)
"""
import json, math, struct, sys

import numpy as np

E = 64
H = 256
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return dlogits for softmax cross-entropy, averaged over batch."""
    B = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale_emb = math.sqrt(6.0 / (256 + E))
    emb = (rng.uniform(-1, 1, (256, E)) * scale_emb).astype(np.float32)
    D = d * E
    scale_w1 = math.sqrt(6.0 / (D + H))
    W1 = (rng.uniform(-1, 1, (D, H)) * scale_w1).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    scale_w2 = math.sqrt(6.0 / (H + C))
    W2 = (rng.uniform(-1, 1, (H, C)) * scale_w2).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # emb_lookup: (B, d, E)
            emb_seq = emb[xb]                    # (B, d, E)
            flat = emb_seq.reshape(B, D)         # (B, D)
            hidden_pre = flat @ W1 + b1          # (B, H)
            hidden = np.maximum(hidden_pre, 0)   # ReLU
            logits = hidden @ W2 + b2            # (B, C)

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # Backward
            dW2 = hidden.T @ dlogits + L2 * W2    # (H, C)
            db2 = dlogits.sum(axis=0)             # (C,)

            dhidden = dlogits @ W2.T              # (B, H)
            dhidden_pre = dhidden * (hidden_pre > 0)  # ReLU grad

            dW1 = flat.T @ dhidden_pre + L2 * W1  # (D, H)
            db1 = dhidden_pre.sum(axis=0)         # (H,)

            dflat = dhidden_pre @ W1.T            # (B, D)
            demb_seq = dflat.reshape(B, d, E)     # (B, d, E)

            # Accumulate embedding gradients
            demb = np.zeros((256, E), np.float32)
            for j in range(d):
                bytes_j = xb[:, j]                # (B,)
                # demb[bytes_j] += demb_seq[:, j, :]
                np.add.at(demb, bytes_j, demb_seq[:, j, :])
            demb += L2 * emb

            grads = [demb, dW1, db1, dW2, db2]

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
    magic = 0x53454D42  # 'SEMB'
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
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
/* label-semb inference: shared-embedding MLP.
 * ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x53454D42, d, E, H, C
 *   float32 emb[256*E]
 *   float32 W1[d*E, H], b1[H]
 *   float32 W2[H, C], b2[C]
 */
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
    if (nw < 20 || hd[0] != 0x53454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 +
        (size_t)256 * E * 4 +
        (size_t)d * E * H * 4 + (size_t)H * 4 +
        (size_t)H * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256 * E;
    const float *b1 = W1 + (size_t)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(flat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * E; idx++) sum += flat[idx] * W1[(size_t)idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```