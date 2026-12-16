```hypothesis
Family: label-cnn1 (1-layer 1D CNN with byte embeddings, kernel=3, global average pooling).
Why: Anomalies (spikes, level shifts, frequency changes) manifest as local disruptions in the
sinusoidal pattern. A CNN with weight sharing across time captures these local temporal
structures better than per-byte independent linear models, while global pooling gives a
fixed-size representation for classification. The model is small (embed_dim=16, channels=32:
~20k params), deterministic, and fast in C (embedding lookup + conv + pool + linear).
Failure signal: dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-cnn1: 1-layer 1D CNN with byte embeddings, kernel=3, global average pooling.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: Embed(256->E) -> Conv1D(k=3, E->H, pad=1) -> ReLU -> GlobalAvgPool -> Linear(H->C)
Exported weights: magic(0x434E4E31), d, E, H, C; embed[E][256]; W[H][E][3]; b_conv[H];
W_fc[C][H]; b_fc[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

E = 16          # embedding dimension
H = 32          # conv channels
K = 3           # kernel size (odd, symmetric padding)
PAD = K // 2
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_bytes.shape[1], card["classes"]
    assert d == 64 and C == 2
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.uniform(-1, 1, (E, 256)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (H, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_fc = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [embed, W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # [B, d]
            yy = y[idx]                # [B]
            B = len(idx)

            # Forward
            # Embedding: [B, d, E]
            x_emb = embed[:, xb].transpose(1, 2, 0)  # [B, d, E] after transpose? Let's do [B, d, E]
            # Actually embed[:, xb] gives [E, B, d] -> transpose to [B, d, E]
            x_emb = embed[:, xb].transpose(1, 2, 0)  # [B, d, E]

            # Conv1D with padding=1: input [B, d, E], kernel [H, E, K], output [B, d, H]
            # Pad along time dimension
            x_pad = np.pad(x_emb, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')  # [B, d+2, E]
            conv_out = np.zeros((B, d, H), np.float32)
            for h in range(H):
                for k in range(K):
                    conv_out[:, :, h] += x_pad[:, k:k+d, :] @ W_conv[h, :, k].T  # [B, d] += [B, d, E] @ [E] -> [B, d]
            conv_out += b_conv
            # ReLU
            h_act = np.maximum(conv_out, 0)

            # Global average pooling over time: [B, H]
            pooled = h_act.mean(axis=1)

            # FC
            logits = pooled @ W_fc.T + b_fc  # [B, C]

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # [B, C]

            # Backprop
            # FC gradients
            grad_W_fc = grad_logits.T @ pooled + L2 * W_fc  # [C, H]
            grad_b_fc = grad_logits.sum(axis=0)             # [C]

            # Pooling gradient: [B, H]
            grad_pooled = grad_logits @ W_fc  # [B, H]
            # Broadcast to time: [B, d, H]
            grad_h_act = grad_pooled[:, None, :] / d

            # ReLU gradient
            grad_conv = grad_h_act * (conv_out > 0)

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 1))  # [H]
            grad_x_pad = np.zeros_like(x_pad)

            for h in range(H):
                for k in range(K):
                    # grad_W_conv[h, :, k] = x_pad[:, k:k+d, :].T @ grad_conv[:, :, h]
                    grad_W_conv[h, :, k] = x_pad[:, k:k+d, :].transpose(0, 2, 1).reshape(B*E, d) @ grad_conv[:, :, h].reshape(B*d, 1) / B  # Wrong shape
                    # Let's do it properly
                    # x_pad[:, k:k+d, :] is [B, d, E], grad_conv[:, :, h] is [B, d]
                    # We want [E] = sum_{b,t} x_pad[b,t,:] * grad_conv[b,t]
                    grad_W_conv[h, :, k] = np.einsum('bde,bd->e', x_pad[:, k:k+d, :], grad_conv[:, :, h]) / B
                    # grad_x_pad[:, k:k+d, :] += grad_conv[:, :, h][:, :, None] * W_conv[h, :, k][None, None, :]
                    grad_x_pad[:, k:k+d, :] += grad_conv[:, :, h][:, :, None] * W_conv[h, :, k][None, None, :]

            # Remove padding from grad_x_pad -> grad_x_emb [B, d, E]
            grad_x_emb = grad_x_pad[:, PAD:PAD+d, :]

            # Embedding gradient: embed[E, 256]
            grad_embed = np.zeros_like(embed)
            # xb is [B, d] uint8 indices
            # grad_x_emb is [B, d, E]
            # For each position, accumulate grad into embed[:, token]
            for b in range(B):
                for j in range(d):
                    token = xb[b, j]
                    grad_embed[:, token] += grad_x_emb[b, j, :]
            grad_embed += L2 * embed

            grads = [grad_embed, grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434E4E31 ("CNN1" in little-endian ASCII)
    out = struct.pack("<5i", 0x434E4E31, d, E, H, C)
    out += embed.astype("<f4").tobytes()          # [E, 256]
    out += W_conv.astype("<f4").tobytes()         # [H, E, K]
    out += b_conv.astype("<f4").tobytes()         # [H]
    out += W_fc.astype("<f4").tobytes()           # [C, H]
    out += b_fc.astype("<f4").tobytes()           # [C]
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
 * 1-layer 1D CNN: Embed(256->E) -> Conv1D(k=3, pad=1, E->H) -> ReLU -> GlobalAvgPool -> Linear(H->C)
 * Weights layout (little-endian): magic(0x434E4E31), d, E, H, C;
 *   embed[E][256]; W_conv[H][E][3]; b_conv[H]; W_fc[C][H]; b_fc[C] (all float32). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)E * 256 + (long)H * E * 3 + H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += (long)E * 256;
    const float *W_conv = p; p += (long)H * E * 3;
    const float *b_conv = p; p += H;
    const float *W_fc = p; p += (long)C * H;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_emb = malloc((size_t)d * E * sizeof(float));
    float *conv_out = malloc((size_t)d * H * sizeof(float));
    float *pooled = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup: x_emb[t, e] = embed[e, xi[t]]
        for (int t = 0; t < d; t++) {
            const float *emb_row = embed + (long)xi[t] * E;
            float *dst = x_emb + (long)t * E;
            memcpy(dst, emb_row, (size_t)E * sizeof(float));
        }

        // Conv1D with padding=1, kernel=3
        // conv_out[t, h] = b_conv[h] + sum_{k=-1..1} sum_e x_emb[t+k, e] * W_conv[h, e, k+1]
        // For t=0, k=-1 uses zero padding; t=d-1, k=1 uses zero padding.
        for (int h = 0; h < H; h++) {
            for (int t = 0; t < d; t++) {
                float acc = b_conv[h];
                for (int kk = 0; kk < 3; kk++) {
                    int tp = t + kk - 1;
                    if (tp >= 0 && tp < d) {
                        const float *w = W_conv + ((long)h * E + 0) * 3 + kk;
                        const float *xp = x_emb + (long)tp * E;
                        for (int e = 0; e < E; e++) acc += xp[e] * w[e * 3];
                    }
                }
                conv_out[(long)t * H + h] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // Global average pooling over time
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[(long)t * H + h];
            pooled[h] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int h = 0; h < H; h++) acc += pooled[h] * W_fc[(long)c * H + h];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```