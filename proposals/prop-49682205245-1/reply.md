```hypothesis
Family: label-char-cnn. A tiny 1D CNN over learned character embeddings with kernel sizes 2, 3, 4 (32 filters each), global max-pooling, and a linear classifier. Why: Parameter sharing across positions captures n-gram statistics efficiently; distributed embeddings generalize better than count-based Kneser-Ney on 24k samples. Fixed small architecture (12K params) ensures fast inference. Failure: dev accuracy ≤ 0.45 (below label-gbdt) indicates insufficient capacity or optimization issues.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 16          # embedding dimension
F = 32          # filters per kernel size
K_SIZES = [2, 3, 4]
BATCH = 64
EPOCHS = 50
LR = 1e-3
L2 = 1e-4
SEED = 1

MAGIC = 0x314E4E43  # 'CNN1' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 16 and C == 65

    # Build byte->index mapping from class_chars
    char_to_idx = {ord(c): i for i, c in enumerate(card["class_chars"])}
    map_table = np.zeros(256, dtype=np.uint8)
    for bval, idx in char_to_idx.items():
        map_table[bval] = idx
    X = map_table[X_bytes]  # (n, d) indices 0..64

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (C, E)
    embed = (rng.normal(0, 0.01, (C, E))).astype(np.float32)
    # Conv weights and biases for each kernel size
    conv_w = []  # list of (F, k*E)
    conv_b = []  # list of (F,)
    for k in K_SIZES:
        fan_in = k * E
        w = (rng.uniform(-1, 1, (F, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        b = np.zeros(F, dtype=np.float32)
        conv_w.append(w)
        conv_b.append(b)
    # Linear: (3F, C)
    lin_in = 3 * F
    lin_w = (rng.uniform(-1, 1, (lin_in, C)) * math.sqrt(6.0 / lin_in)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [embed] + conv_w + conv_b + [lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute window lengths
    Ls = [d - k + 1 for k in K_SIZES]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        correct = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # ---- Forward ----
            # Embedding lookup
            x_emb = embed[xb]    # (B, d, E)

            pool_outs = []
            argmax_idxs = []
            conv_outs = []
            x_wins = []  # store for backward

            for ki, k in enumerate(K_SIZES):
                L = Ls[ki]
                # Sliding windows: (B, L, k, E)
                x_win = np.lib.stride_tricks.sliding_window_view(x_emb, (k, E), axis=(1, 2)).squeeze(3)  # (B, L, k, E)
                x_win_flat = x_win.reshape(B, L, k * E)  # (B, L, k*E)
                # Conv
                w = conv_w[ki]   # (F, k*E)
                b = conv_b[ki]   # (F,)
                conv_out = x_win_flat @ w.T + b  # (B, L, F)
                # ReLU
                relu_out = np.maximum(conv_out, 0)
                # Max pool over time
                argmax_idx = np.argmax(relu_out, axis=1)  # (B, F)
                pool_out = relu_out[np.arange(B)[:, None], argmax_idx, np.arange(F)]  # (B, F)

                pool_outs.append(pool_out)
                argmax_idxs.append(argmax_idx)
                conv_outs.append(conv_out)
                x_wins.append(x_win_flat)

            pool_concat = np.concatenate(pool_outs, axis=1)  # (B, 3F)
            # Linear
            logits = pool_concat @ lin_w + lin_b  # (B, C)

            # Softmax + cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            epoch_loss += loss * B
            pred = probs.argmax(axis=1)
            correct += (pred == yb).sum()

            # ---- Backward ----
            # dlogits = probs - one_hot
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Linear grads
            dlin_w = pool_concat.T @ dlogits  # (3F, C)
            dlin_b = dlogits.sum(axis=0)      # (C,)
            dpool_concat = dlogits @ lin_w.T  # (B, 3F)

            # L2 regularization on weights (not biases)
            dlin_w += L2 * lin_w

            # Split dpool_concat per kernel size
            dpool_splits = np.split(dpool_concat, 3, axis=1)  # each (B, F)

            # Backward through each kernel size
            dx_emb = np.zeros_like(x_emb)  # (B, d, E)
            grads_conv_w = []
            grads_conv_b = []

            for ki, k in enumerate(K_SIZES):
                L = Ls[ki]
                dpool = dpool_splits[ki]          # (B, F)
                argmax = argmax_idxs[ki]          # (B, F)
                conv_out = conv_outs[ki]          # (B, L, F)
                x_win_flat = x_wins[ki]           # (B, L, k*E)
                w = conv_w[ki]                    # (F, k*E)

                # Max pool backward
                drelu = np.zeros_like(conv_out)
                drelu[np.arange(B)[:, None], argmax, np.arange(F)] = dpool
                # ReLU backward
                drelu *= (conv_out > 0)

                # Conv weight grad
                # dW = drelu.transpose(0,2,1).reshape(-1, F).T @ x_win_flat.reshape(-1, k*E)
                # Vectorized einsum
                dW = np.einsum('blf,ble->fe', drelu, x_win_flat)  # (F, k*E)
                db = drelu.sum(axis=(0, 1))

                # L2
                dW += L2 * w

                # Input gradient (to embedding)
                dx_win_flat = drelu @ w  # (B, L, k*E)
                dx_win = dx_win_flat.reshape(B, L, k, E)  # (B, L, k, E)
                # Scatter-add to dx_emb
                for i in range(k):
                    dx_emb[:, i:i+L, :] += dx_win[:, :, i, :]

                grads_conv_w.append(dW)
                grads_conv_b.append(db)

            # Embedding gradient
            dembed = np.zeros_like(embed)
            np.add.at(dembed, xb.ravel(), dx_emb.reshape(-1, E))

            # ---- Adam update ----
            t += 1
            all_grads = [dembed] + grads_conv_w + grads_conv_b + [dlin_w, dlin_b]
            for i, (p, g) in enumerate(zip(params, all_grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        acc = correct / n
        print(f"epoch {epoch+1}: loss={epoch_loss/n:.4f}, acc={acc:.4f}", file=sys.stderr)

    # ---- Save weights ----
    # Header: magic, E, F, d, C
    header = struct.pack("<5i", MAGIC, E, F, d, C)
    # Map table (256 uint8)
    map_bytes = map_table.tobytes()
    # Embedding
    embed_bytes = embed.astype("<f4").tobytes()
    # Conv weights and biases
    conv_bytes = b""
    for ki in range(3):
        conv_bytes += conv_w[ki].astype("<f4").tobytes()
        conv_bytes += conv_b[ki].astype("<f4").tobytes()
    # Linear
    lin_bytes = lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()

    out = header + map_bytes + embed_bytes + conv_bytes + lin_bytes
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
    unsigned char *wdata = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t *)wdata;
    if (hd[0] != 0x314E4E43) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], F = hd[2], d = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E != 16 || F != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const unsigned char *map = wdata + 20;
    const float *embed = (const float *)(map + 256);
    const float *conv_w[3];
    const float *conv_b[3];
    const float *p = embed + 65 * E;
    for (int ki = 0; ki < 3; ki++) {
        int k = ki + 2;
        conv_w[ki] = p; p += F * k * E;
        conv_b[ki] = p; p += F;
    }
    const float *lin_w = p; p += 3 * F * C;
    const float *lin_b = p; p += C;

    // Validate total size
    long expected = 20 + 256 + (65*E + (2*E+3*E+4*E)*F + 3*F + 3*F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *pool_concat = malloc(3 * F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *exp_logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            int idx = map[xi[j]];
            const float *e = embed + idx * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }

        // Convolution + max pool for each kernel size
        int pool_idx = 0;
        for (int ki = 0; ki < 3; ki++) {
            int k = ki + 2;
            int L = d - k + 1;
            const float *w = conv_w[ki];
            const float *b = conv_b[ki];
            for (int f = 0; f < F; f++) {
                float max_val = -1e30f;
                for (int t = 0; t < L; t++) {
                    float sum = b[f];
                    const float *wf = w + f * k * E;
                    for (int kk = 0; kk < k; kk++) {
                        const float *x_win = x_emb + (t + kk) * E;
                        for (int e = 0; e < E; e++) {
                            sum += x_win[e] * wf[kk * E + e];
                        }
                    }
                    if (sum > max_val) max_val = sum;
                }
                // ReLU
                if (max_val < 0) max_val = 0;
                pool_concat[pool_idx++] = max_val;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < 3 * F; f++) {
                sum += pool_concat[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < C; c++) {
            if (logits[c] > best_val) {
                best_val = logits[c];
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(pool_concat); free(logits); free(exp_logits);
    if (x) free(x);
    free(wdata);
    return 0;
}
```