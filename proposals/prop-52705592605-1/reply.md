```hypothesis
The label-cnn1d family uses a shared byte embedding followed by a 1D convolution (kernel 3, 16 filters), ReLU, global max pooling, and a linear head. This captures local temporal patterns (spikes, frequency shifts) that a per-position linear model misses, while staying tiny (≈10 KB weights) and fast (≈25k FLOPs/item). If dev accuracy does not exceed label-linear, the anomalies may be too global or the receptive field too small.
```
```python
"""label-cnn1d: 1D CNN with shared embedding for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: embed(256->E), conv1d(F filters, kernel K), ReLU, global max pool, linear(C).
Exported binary: magic 0x434E4E31, d,E,F,K,C; float32 arrays in order.
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori)
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size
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

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return (probs / N).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Initialize weights
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    T = 64 - K + 1  # conv output length

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, 64, E)
            emb = embed[xb]      # (B, 64, E)
            # Conv: (B, T, F)
            conv_out = np.zeros((B, T, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += emb[:, k:k+T, :] @ conv_w[f, k].T
            conv_out += conv_b
            # ReLU
            hidden = np.maximum(conv_out, 0)
            # Global max pool over time: (B, F)
            pooled = hidden.max(axis=1)
            # Linear
            logits = pooled @ fc_w + fc_b  # (B, C)

            # Loss gradient
            g = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward
            # fc_w, fc_b
            grad_fc_w = pooled.T @ g + L2 * fc_w
            grad_fc_b = g.sum(axis=0)
            # pooled gradient
            g_pooled = g @ fc_w.T  # (B, F)
            # max pool gradient: route to argmax positions
            g_hidden = np.zeros_like(hidden)
            for f in range(F):
                argmax_t = hidden[:, :, f].argmax(axis=1)
                g_hidden[np.arange(B), argmax_t, f] = g_pooled[:, f]
            # ReLU gradient
            g_hidden[hidden == 0] = 0
            # Conv gradient
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = g_hidden.sum(axis=(0,1))
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = emb[:, k:k+T, :].transpose(0,2,1) @ g_hidden[:, :, f:f+1]
                    grad_conv_w[f, k] = grad_conv_w[f, k].squeeze(-1).T + L2 * conv_w[f, k]
            # Embedding gradient
            grad_embed = np.zeros_like(embed)
            for f in range(F):
                for k in range(K):
                    g_emb = g_hidden[:, :, f:f+1] @ conv_w[f, k:k+1]  # (B, T, E)
                    # scatter-add to grad_embed at positions xb[:, k:k+T]
                    np.add.at(grad_embed, xb[:, k:k+T].reshape(-1), g_emb.reshape(-1, E))
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, E, F, K, C (6 int32)
    hdr = struct.pack("<6i", 0x434E4E31, d, E, F, K, C)
    body = b""
    body += embed.astype("<f4").tobytes()
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += fc_w.astype("<f4").tobytes()
    body += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format: magic 0x434E4E31, d,E,F,K,C (int32), then float32 arrays:
 *   embed[256*E], conv_w[F*K*E], conv_b[F], fc_w[F*C], fc_b[C].
 */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K <= 0 || K > d) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    int T = d - K + 1;
    size_t expected = 24
        + 4 * (256 * E + F * K * E + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + F * K * E;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers (max sizes: E=8, F=16, T=62, C=2)
    float emb[64][8];          // max d=64, E=8
    float conv_out[62][16];    // max T=62, F=16
    float pooled[16];          // max F=16
    float logits[2];           // C=2

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = embed + xi[t] * E;
            for (int j = 0; j < E; j++) emb[t][j] = e[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + (f * K + kk) * E;
                    for (int j = 0; j < E; j++) sum += emb[t + kk][j] * w[j];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < T; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```