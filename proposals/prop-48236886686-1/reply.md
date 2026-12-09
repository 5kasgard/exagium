```hypothesis
label-embed: Character embedding + position encoding + shallow MLP. Learns dense byte embeddings shared across 16 context positions with learned position vectors, feeding a ReLU hidden layer. Beats Kneser-Ney by generalizing across similar characters (e.g., vowels, punctuation) and capturing positional syntax. Fails if 24k examples too few to learn useful embeddings vs. n-gram counts.
```
```python
"""label-embed: Character embedding + position encoding + shallow MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: 256×E byte embeddings (shared) + 16×E position embeddings → concat (16E) → ReLU(H) → 65 logits.
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(50, ceil(600000/n)). Exports flat float32 tables for C inference."""
import json, math, struct, sys

import numpy as np

E = 32          # embedding dimension
H = 128         # hidden size (0 = linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 50
MAGIC = 0x44424D45  # 'EMBD' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(logits, targets):
    """Return dL/dlogits for cross-entropy, shape (B, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return (probs / len(targets)).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]          # 24000
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.02, (256, E))).astype(np.float32)           # byte embeddings
    pos_emb = (rng.normal(0, 0.02, (d, E))).astype(np.float32)         # position embeddings
    fan_in = d * E
    if H:
        W1 = (rng.normal(0, math.sqrt(2.0 / fan_in), (H, fan_in))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(6.0 / (H + C)), (C, H))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, pos_emb, W1, b1, W2, b2]
    else:
        W1 = (rng.normal(0, math.sqrt(6.0 / (fan_in + C)), (C, fan_in))).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [emb, pos_emb, W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Build input: concatenate (emb[byte] + pos_emb) for each position → (B, d*E)
            z = np.empty((B, d * E), np.float32)
            for j in range(d):
                z[:, j*E:(j+1)*E] = emb[xb[:, j]] + pos_emb[j]

            # Forward
            if H:
                a = z @ W1.T + b1
                h = np.maximum(a, 0, dtype=np.float32)
                logits = h @ W2.T + b2
            else:
                logits = z @ W1.T + b1

            # Loss gradient
            g = softmax_grad(logits, yb)          # (B, C)

            # Backward
            if H:
                grad_W2 = g.T @ h + L2 * W2                   # (C, H)
                grad_b2 = g.sum(axis=0)                       # (C,)
                gh = g @ W2                                    # (B, H)
                gh[a <= 0] = 0.0                               # ReLU grad
                grad_W1 = gh.T @ z + L2 * W1                   # (H, d*E)
                grad_b1 = gh.sum(axis=0)                       # (H,)
                gz = gh @ W1                                   # (B, d*E)
            else:
                grad_W1 = g.T @ z + L2 * W1                    # (C, d*E)
                grad_b1 = g.sum(axis=0)                        # (C,)
                gz = g @ W1                                    # (B, d*E)

            # Gradients for embeddings (scatter-add)
            grad_emb = np.zeros_like(emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            for j in range(d):
                slice_j = slice(j*E, (j+1)*E)
                np.add.at(grad_emb, xb[:, j], gz[:, slice_j])
                grad_pos_emb[j] += gz[:, slice_j].sum(axis=0)
            grad_emb += L2 * emb
            grad_pos_emb += L2 * pos_emb

            grads = [grad_emb, grad_pos_emb]
            if H:
                grads += [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grads += [grad_W1, grad_b1]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, E, H, C; then emb[256][E], pos_emb[d][E], W1, b1, [W2, b2]
    W = H if H else C
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    body = (
        emb.astype("<f4").tobytes() +
        pos_emb.astype("<f4").tobytes() +
        params[2].astype("<f4").tobytes() +  # W1
        params[3].astype("<f4").tobytes()    # b1
    )
    if H:
        body += params[4].astype("<f4").tobytes() + params[5].astype("<f4").tobytes()  # W2, b2
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weight format (little-endian):
 *   int32 magic=0x44424D45, d=16, E, H, C=65
 *   float32 emb[256][E], pos_emb[d][E]
 *   float32 W1[H][d*E], b1[H]
 *   if H>0: float32 W2[C][H], b2[C]  else: W1[C][d*E], b1[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x44424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    int W = H ? H : C;
    long expected = 20L
        + 4L * (256L * E + d * E)           // emb, pos_emb
        + 4L * ((long)W * d * E + W)        // W1, b1
        + (H ? 4L * ((long)C * H + C) : 0); // W2, b2
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256L * E;
    const float *pos_emb = p; p += d * E;
    const float *W1 = p; p += (long)W * d * E;
    const float *b1 = p; p += W;
    const float *W2 = H ? p : NULL; if (H) p += (long)C * H;
    const float *b2 = H ? p : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embedding: for each position j, emb[xi[j]] + pos_emb[j]
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            const float *pe = pos_emb + (long)j * E;
            float *hj = hidden + j * E;
            for (int eidx = 0; eidx < E; eidx++) hj[eidx] = e[eidx] + pe[eidx];
        }

        // Hidden layer (or output if linear)
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                const float *w = W1 + (long)h * d * E;
                for (int f = 0; f < d * E; f++) sum += hidden[f] * w[f];
                hidden[h] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                const float *w = W2 + (long)c * H;
                for (int h = 0; h < H; h++) sum += hidden[h] * w[h];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                const float *w = W1 + (long)c * d * E;
                for (int f = 0; f < d * E; f++) sum += hidden[f] * w[f];
                scores[c] = sum;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```