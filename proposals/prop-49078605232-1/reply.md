```hypothesis
The label-conv1d family uses a 1D convolutional network: byte embeddings (256→32), a width-3 convolution with 64 filters and ReLU, global max-pooling, and a dense layer to 65 classes. Convolutions capture local n-gram patterns with weight sharing and distributed representations, generalizing better than fixed n-grams. It should beat label-kn (0.5157) by learning hierarchical features. If dev accuracy < 0.45, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters
E = 32          # embedding dimension
K = 3           # kernel size
F = 64          # number of filters
C = 65          # output classes (from card)
D = 16          # input length (from card)

# Training hyperparameters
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
    # card["input"]["bytes"] == 16, card["classes"] == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    def xavier(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)

    emb = xavier(256, E)                 # (256, E)
    conv_w = xavier(K * E, F).reshape(K, E, F)  # (K, E, F)
    conv_b = np.zeros(F, np.float32)
    dense_w = xavier(F, C)               # (F, C)
    dense_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x_batch):
        # x_batch: (B, D) uint8
        B = x_batch.shape[0]
        # Embedding lookup: (B, D, E)
        x_emb = emb[x_batch]  # (B, D, E)
        # Convolution: valid, output length D - K + 1
        out_len = D - K + 1
        conv_out = np.zeros((B, out_len, F), np.float32)
        for i in range(out_len):
            window = x_emb[:, i:i+K, :]  # (B, K, E)
            # (B, K, E) @ (K, E, F) -> (B, F)
            conv_out[:, i, :] = np.einsum('bke,kef->bf', window, conv_w) + conv_b
        # ReLU
        conv_out = np.maximum(conv_out, 0)
        # Global max pooling over positions
        pooled = conv_out.max(axis=1)  # (B, F)
        # Dense
        logits = pooled @ dense_w + dense_b  # (B, C)
        return logits, x_emb, conv_out, pooled

    def softmax_cross_entropy_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, x_emb, conv_out, pooled = forward(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Gradients
            g_dense_w = pooled.T @ g_logits  # (F, C)
            g_dense_b = g_logits.sum(axis=0)  # (C,)
            g_pooled = g_logits @ dense_w.T  # (B, F)

            # Max pooling backward: only max position gets gradient
            g_conv_out = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)  # (B, F)
            for b in range(xb.shape[0]):
                for f in range(F):
                    g_conv_out[b, max_pos[b, f], f] = g_pooled[b, f]

            # ReLU backward
            g_conv_out[conv_out <= 0] = 0

            # Convolution backward
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_conv_out.sum(axis=(0, 1))  # (F,)
            g_x_emb = np.zeros_like(x_emb)
            out_len = D - K + 1
            for i in range(out_len):
                window = x_emb[:, i:i+K, :]  # (B, K, E)
                g_win = g_conv_out[:, i, :]  # (B, F)
                # g_conv_w += window^T @ g_win  -> (K, E, F)
                g_conv_w += np.einsum('bke,bf->kef', window, g_win)
                # g_x_emb[:, i:i+K, :] += g_win @ conv_w^T
                g_x_emb[:, i:i+K, :] += np.einsum('bf,kef->bke', g_win, conv_w)

            # Embedding backward: scatter add
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, xb, g_x_emb)

            # L2 regularization
            g_emb += L2 * emb
            g_conv_w += L2 * conv_w
            g_dense_w += L2 * dense_w

            grads = [g_emb, g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, D, E, K, F, C; then emb, conv_w, conv_b, dense_w, dense_b (all float32)
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<6i", magic, D, E, K, F, C)
    # Ensure row-major order for C inference
    emb_bytes = emb.astype("<f4").tobytes()  # (256, E)
    conv_w_bytes = conv_w.transpose(1, 2, 0).astype("<f4").tobytes()  # (E, F, K) -> but we want (F, K, E) in C? Let's decide C order.
    # In C we will read as conv_w[F][K][E]. So we need to write F blocks of K*E floats.
    # Our conv_w is (K, E, F). Transpose to (F, K, E)
    conv_w_c = conv_w.transpose(2, 0, 1)  # (F, K, E)
    conv_w_bytes = conv_w_c.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    dense_w_bytes = dense_w.astype("<f4").tobytes()  # (F, C)
    dense_b_bytes = dense_b.astype("<f4").tobytes()

    expected_size = 24 + 256*E*4 + F*K*E*4 + F*4 + F*C*4 + C*4
    out = header + emb_bytes + conv_w_bytes + conv_b_bytes + dense_w_bytes + dense_b_bytes
    assert len(out) == expected_size, f"size mismatch: {len(out)} vs {expected_size}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (D != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24L + 256L*E*4 + (long)F*K*E*4 + F*4 + (long)F*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 24);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate buffers
    float *x_emb = malloc(sizeof(float) * D * E);
    float *conv_out = malloc(sizeof(float) * (D - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Embedding lookup
        for (int d = 0; d < D; d++) {
            const float *e = emb + xi[d] * E;
            for (int j = 0; j < E; j++) x_emb[d * E + j] = e[j];
        }

        // Convolution (valid)
        int out_len = D - K + 1;
        for (int p = 0; p < out_len; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((long)f * K + kk) * E;
                    const float *xp = x_emb + (p + kk) * E;
                    for (int j = 0; j < E; j++) sum += xp[j] * w[j];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x); free(wb);
    return 0;
}
```