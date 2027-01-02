```hypothesis
Family: anocnn (1D CNN with per-position byte embeddings). The 64-sample windows are time-ordered noisy sinusoids; anomalies (spikes, level shifts, frequency changes) manifest as local temporal patterns that a small convolutional layer can detect better than independent per-byte features. A depth-1 CNN with 8 filters, kernel 7, 4-d per-position embeddings, global average pooling, and a 2-class linear head adds ~260 KB weights and ~4k ops/item. If dev accuracy ≤ 0.97 or instructions/item > 10k, the family does not justify its cost.
```

```python
"""anocnn: 1D CNN with per-position embeddings for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: embed[64][256][4] -> conv1d(8 filters, kernel=7, pad=same) -> ReLU -> GAP -> linear(8->2).
Exported as int32 magic 0x414E4F43, d=64, F=8, K=7, E=4, C=2; then float32 embed[d][256][E], conv_w[F][E][K],
conv_b[F], lin_w[F][C], lin_b[C]. Deterministic (seed 1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100,ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
D, E, F, K, C = 64, 4, 8, 7, 2
PAD = K // 2
MAGIC = 0x414E4F43  # "ANOC"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Xavier init for embeddings
    embed = (rng.uniform(-1, 1, (D, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    # Conv weights: [F, E, K]
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear weights: [F, C]
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(z):  # z: [B, D, E]
        # Conv: [B, D, F]
        B = z.shape[0]
        # Pad along time dimension
        zp = np.pad(z, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
        out = np.zeros((B, D, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += zp[:, k:k+D, :] @ conv_w[f].T  # [B, D, E] @ [E, F] -> wait, conv_w[f] is [E, K]
        # Actually: for each filter f, for each position d, sum over k,c: z[d+k-PAD, c] * conv_w[f, c, k]
        # Let's do it properly with loops for clarity (numba would be faster but not allowed)
        out = np.zeros((B, D, F), np.float32)
        for f in range(F):
            for k in range(K):
                w = conv_w[f, :, k]  # [E]
                out[:, :, f] += zp[:, k:k+D, :] @ w  # [B, D]
        out += conv_b
        out = np.maximum(out, 0)  # ReLU
        # Global average pooling: [B, F]
        gap = out.mean(axis=1)
        # Linear: [B, C]
        logits = gap @ lin_w + lin_b
        return logits, out, gap

    def softmax_grad(logits, yy):
        # logits: [B, C], yy: [B]
        S = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # [B, D]
            yb = y[idx]  # [B]
            B = len(yb)
            # Embed: [B, D, E]
            z = embed[np.arange(D), xb.T].transpose(1, 0, 2)  # [B, D, E]
            # Forward
            logits, conv_out, gap = forward(z)
            # Loss gradient
            g_logits = softmax_grad(logits, yb)  # [B, C]
            # Linear grad
            grad_lin_w = gap.T @ g_logits + L2 * lin_w  # [F, C]
            grad_lin_b = g_logits.sum(0)  # [C]
            # GAP grad
            g_gap = g_logits @ lin_w.T  # [B, F]
            # ReLU grad
            g_conv = (conv_out > 0) * (g_gap[:, None, :] / D)  # [B, D, F]
            # Conv grad
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = g_conv.sum(axis=(0, 1))
            zp = np.pad(z, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, :, k] = zp[:, k:k+D, :].transpose(0, 2, 1).reshape(B * E, D) @ g_conv[:, :, f].reshape(B * D, 1)
                    # Wait, shapes: zp[:, k:k+D, :] is [B, D, E], g_conv[:, :, f] is [B, D]
                    # grad_conv_w[f, :, k] should be [E]
                    # sum over b,d: zp[b, d, c] * g_conv[b, d, f]
                    # = zp[:, k:k+D, :].transpose(1,0,2).reshape(D, B*E) @ g_conv[:, :, f].ravel()? No.
                    # Better: einsum or explicit loops for correctness
            # Let's use einsum for clarity and correctness
            grad_conv_w = np.einsum('bde,bdf->efe', zp[:, :D, :], g_conv)  # Wait, indices
            # Actually: for each f, c, k: sum_{b,d} zp[b, d+k, c] * g_conv[b, d, f]
            # = sum_{b,d} zp[b, d, c] * g_conv[b, d-k, f] with padding
            # Let's just compute directly with loops - it's only 8*4*7*64*B ops, B<=64, very fast
            grad_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for c in range(E):
                    for k in range(K):
                        grad_conv_w[f, c, k] = np.sum(zp[:, k:k+D, c] * g_conv[:, :, f]) + L2 * conv_w[f, c, k]
            # Embed grad
            grad_z = np.zeros_like(z)
            for f in range(F):
                for k in range(K):
                    grad_z += g_conv[:, :, f:f+1] * conv_w[f, :, k]  # [B, D, E] += [B, D, 1] * [E] -> broadcast
            grad_embed = np.zeros_like(embed)
            for d in range(D):
                for b in range(B):
                    grad_embed[d, xb[b, d], :] += grad_z[b, d, :]
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic, D, F, K, E, C
    hdr = struct.pack("<6i", MAGIC, D, F, K, E, C)
    # embed [D, 256, E] -> flat
    out = hdr + embed.astype("<f4").tobytes() + conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() \
          + lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anocnn: 1D CNN with per-position embeddings for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights layout (little-endian):
 *   int32 magic=0x414E4F43, d=64, F=8, K=7, E=4, C=2
 *   float32 embed[d][256][E]
 *   float32 conv_w[F][E][K]
 *   float32 conv_b[F]
 *   float32 lin_w[F][C]
 *   float32 lin_b[C] */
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
    if (nw < 24 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], E = hd[4], C = hd[5];
    if (d != 64 || F != 8 || K != 7 || E != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 24
        + (long)d * 256 * E * 4
        + (long)F * E * K * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers (stack-allocated, small)
    float z[64][4];          // embedded input [d][E]
    float zp[64 + 6][4];     // padded [d+2*PAD][E]
    float conv_out[64][8];   // conv output [d][F]
    float gap[8];            // global avg pool [F]
    float logits[2];         // output logits [C]

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed: z[p][e] = embed[p][xi[p]][e]
        for (int p = 0; p < d; p++) {
            const float *e = embed + ((long)p * 256 + xi[p]) * E;
            for (int e = 0; e < E; e++) z[p][e] = e[e];
        }

        // Pad (zero padding)
        for (int p = 0; p < d + 2*PAD; p++) {
            for (int e = 0; e < E; e++) {
                int src = p - PAD;
                zp[p][e] = (src >= 0 && src < d) ? z[src][e] : 0.0f;
            }
        }

        // Conv: conv_out[p][f] = conv_b[f] + sum_{k=0..K-1} sum_{e=0..E-1} zp[p+k][e] * conv_w[f][e][k]
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float acc = conv_b[f];
                for (int k = 0; k < K; k++) {
                    const float *w = conv_w + ((long)f * E + 0) * K + k; // stride: [F][E][K] -> f*E*K + e*K + k
                    for (int e = 0; e < E; e++) {
                        acc += zp[p + k][e] * w[e * K];
                    }
                }
                conv_out[p][f] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p][f];
            gap[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += gap[f] * lin_w[(long)f * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```