```hypothesis
A 1D CNN with learned character embeddings captures local n-gram patterns (like Kneser-Ney) but generalizes better via distributed representations. With 16-byte context, kernel size 3, 32 filters, and embedding dim 16, it should exceed 0.5157 dev accuracy while staying far cheaper than label-gbdt. Failure to beat 0.5157 would indicate insufficient capacity or poor optimization.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture hyperparameters
E = 16          # embedding dimension
K = 3           # kernel size
F = 32          # number of filters
C = 65          # number of classes (from card)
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
    class_chars = card["class_chars"]   # list of 65 single-char strings
    # Build byte->class index mapping (0..64), 255 for unknown
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Map raw bytes to class indices 0..64
    X = byte_to_class[X_raw]
    # Sanity: all mapped
    assert (X != 255).all()

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / C)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute embedding lookup for all 65 classes (C x E)
    # Training loop
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16) int64
            yb = y[idx]          # (B,)

            # Embedding: (B, 16, E)
            x_emb = emb[xb]      # (B, 16, E)

            # Conv1d valid: output length L = 16 - K + 1 = 14
            L = d - K + 1
            conv_out = np.zeros((len(yb), F, L), np.float32)
            for f in range(F):
                for pos in range(L):
                    window = x_emb[:, pos:pos+K, :]  # (B, K, E)
                    # (B, K, E) @ (E, K) -> (B,) but we have filters (E, K) per filter
                    # conv_w[f] is (E, K), we need sum_{k,e} window[:,k,e] * conv_w[f,e,k]
                    conv_out[:, f, pos] = np.einsum('bke,ek->b', window, conv_w[f]) + conv_b[f]

            # ReLU
            np.maximum(conv_out, 0, out=conv_out)

            # Global max pooling over L
            pooled = conv_out.max(axis=2)  # (B, F)

            # Linear
            logits = pooled @ lin_w.T + lin_b  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)  # (B, C)

            # Gradients
            grad_lin_w = grad_logits.T @ pooled + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w  # (B, F)

            # Backprop through max pooling
            grad_conv_out = np.zeros_like(conv_out)
            for f in range(F):
                for pos in range(L):
                    mask = (conv_out[:, f, pos] == pooled[:, f])
                    grad_conv_out[mask, f, pos] = grad_pooled[mask, f]

            # Backprop through ReLU
            grad_conv_out[conv_out == 0] = 0

            # Backprop through convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_x_emb = np.zeros_like(x_emb)
            for f in range(F):
                for pos in range(L):
                    window = x_emb[:, pos:pos+K, :]  # (B, K, E)
                    g = grad_conv_out[:, f, pos][:, None, None]  # (B,1,1)
                    grad_conv_w[f] += np.einsum('bke,b->ek', window, grad_conv_out[:, f, pos])
                    grad_conv_b[f] += grad_conv_out[:, f, pos].sum()
                    grad_x_emb[:, pos:pos+K, :] += g * conv_w[f][None, :, :]  # (B,K,E) += (B,1,1)*(E,K) -> broadcasting

            # Backprop through embedding (accumulate per class)
            grad_emb = np.zeros_like(emb)
            for c in range(C):
                mask = (xb == c)
                if mask.any():
                    grad_emb[c] = grad_x_emb[mask].sum(axis=(0,1))

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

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
    # Format: magic, d, E, K, F, C, then arrays in order:
    # byte_to_class[256] (uint8), emb[C*E], conv_w[F*E*K], conv_b[F], lin_w[C*F], lin_b[C]
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<6i", magic, d, E, K, F, C)
    arrs = [
        byte_to_class.astype(np.uint8),
        emb.astype("<f4"),
        conv_w.astype("<f4"),
        conv_b.astype("<f4"),
        lin_w.astype("<f4"),
        lin_b.astype("<f4"),
    ]
    data = header + b"".join(a.tobytes() for a in arrs)
    open(sys.argv[4], "wb").write(data)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 16 || E != 16 || K != 3 || F != 32 || C != 65) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    // Expected weight size
    long expected = 24
        + 256                           // byte_to_class
        + (long)C * E * 4               // emb
        + (long)F * E * K * 4           // conv_w
        + (long)F * 4                   // conv_b
        + (long)C * F * 4               // lin_w
        + (long)C * 4;                  // lin_b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *base = (unsigned char *)hd;
    unsigned char *byte_to_class = base + 24;
    float *emb = (float *)(byte_to_class + 256);
    float *conv_w = emb + (long)C * E;
    float *conv_b = conv_w + (long)F * E * K;
    float *lin_w = conv_b + F;
    float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_emb = malloc(sizeof(float) * d * E);          // 16*16
    float *conv_out = malloc(sizeof(float) * F * (d - K + 1)); // 32*14
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            unsigned char b = xi[p];
            int cls = byte_to_class[b];
            if (cls == 255) { fprintf(stderr, "unknown byte %d at pos %d\n", b, p); return 3; }
            const float *e = emb + (long)cls * E;
            memcpy(x_emb + p * E, e, sizeof(float) * E);
        }

        // Conv1d valid, ReLU, global max pool
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int pos_out = 0; pos_out < L; pos_out++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *win = x_emb + (pos_out + kk) * E;
                    const float *w = conv_w + ((long)f * E + 0) * K + kk;
                    for (int e = 0; e < E; e++) {
                        sum += win[e] * w[e * K];
                    }
                }
                if (sum > max_val) max_val = sum;
                // store for ReLU? we only need max, but ReLU is applied before pooling.
                // Actually we need ReLU then max. So compute sum, apply ReLU, then max.
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum; // redundant, but correct if we didn't ReLU before.
                // Wait: we must apply ReLU then max. So:
                // sum = max(0, sum); then max_val = max(max_val, sum).
                // The above does that.
            }
            pooled[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            const float *w = lin_w + (long)c * F;
            for (int f = 0; f < F; f++) sum += pooled[f] * w[f];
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