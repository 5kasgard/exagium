```hypothesis
A small Elman RNN (tanh, 32-dim embeddings, 64 hidden units) captures sequential dependencies
better than fixed-order n-grams. With ~25k parameters it trains in seconds on 24k examples and
runs at ~10k Ir/item. If dev accuracy ≤ 0.5157 (Kneser-Ney), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (no tuning needed)
E, H, C = 32, 64, 65
SEED, LR, L2, BATCH, SAMPLES = 1, 0.01, 1e-4, 64, 600000
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x524E4E  # 'RNN'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    byte_to_idx = {ord(c): i for i, c in enumerate(class_chars)}

    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])

    n = len(X_bytes)
    X = np.zeros((n, 16), dtype=np.int32)
    for i, seq in enumerate(X_bytes):
        for j, b in enumerate(seq):
            X[i, j] = byte_to_idx[b]
    y = np.array([byte_to_idx[r[0]] for r in y_bytes], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    # Xavier init
    W_emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / (C + E))).astype(np.float32)
    W_eh  = (rng.uniform(-1, 1, (H, E)) * math.sqrt(6.0 / (H + E))).astype(np.float32)
    W_hh  = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h   = np.zeros(H, np.float32)
    W_ho  = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / (C + H))).astype(np.float32)
    b_o   = np.zeros(C, np.float32)

    params = [W_emb, W_eh, W_hh, b_h, W_ho, b_o]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    epochs = min(100, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # Forward pass, store h for BPTT
            h = np.zeros((B, H), np.float32)
            hs = np.zeros((17, B, H), np.float32)  # hs[0]=0
            for step in range(16):
                e = W_emb[xb[:, step]]          # (B, E)
                h = np.tanh(e @ W_eh.T + h @ W_hh.T + b_h)
                hs[step + 1] = h
            logits = h @ W_ho.T + b_o            # (B, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # Gradients for output layer
            grad_W_ho = grad_logits.T @ h + L2 * W_ho
            grad_b_o  = grad_logits.sum(axis=0)

            # Backprop through time
            grad_h = grad_logits @ W_ho  # (B, H)
            grad_W_eh = np.zeros_like(W_eh)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h  = np.zeros_like(b_h)
            grad_W_emb = np.zeros_like(W_emb)

            for step in reversed(range(16)):
                h_t = hs[step + 1]
                h_prev = hs[step]
                tanh_grad = (1 - h_t * h_t) * grad_h  # (B, H)

                grad_b_h += tanh_grad.sum(axis=0)
                grad_W_eh += tanh_grad.T @ W_emb[xb[:, step]]
                grad_W_hh += tanh_grad.T @ h_prev

                # Gradient to embedding
                grad_e = tanh_grad @ W_eh  # (B, E)
                for b in range(B):
                    grad_W_emb[xb[b, step]] += grad_e[b]

                grad_h = tanh_grad @ W_hh  # propagate to previous step

            grads = [grad_W_emb, grad_W_eh, grad_W_hh, grad_b_h, grad_W_ho, grad_b_o]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights: magic, version, E, H, C, then arrays in order
    out = struct.pack("<5i", MAGIC, 1, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + 4L * ((long)C * E + (long)H * E + (long)H * H + H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_emb = p; p += (long)C * E;
    const float *W_eh  = p; p += (long)H * E;
    const float *W_hh  = p; p += (long)H * H;
    const float *b_h   = p; p += H;
    const float *W_ho  = p; p += (long)C * H;
    const float *b_o   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *e = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *emb = W_emb + (long)xi[step] * E;
            memcpy(e, emb, E * sizeof(float));

            // h_new = tanh(e @ W_eh^T + h @ W_hh^T + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k_ = 0; k_ < E; k_++) sum += e[k_] * W_eh[(long)j * E + k_];
                for (int k_ = 0; k_ < H; k_++) sum += h[k_] * W_hh[(long)j * H + k_];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // logits = h @ W_ho^T + b_o
        for (int c = 0; c < C; c++) {
            float sum = b_o[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_ho[(long)c * H + j];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```