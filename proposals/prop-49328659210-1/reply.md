```hypothesis
A small recurrent neural network (label-rnn) with shared weights across the 16-byte context can capture sequential dependencies better than n-gram models. The RNN processes bytes step-by-step with a hidden state, learning long-range patterns in the text. If dev accuracy does not exceed 0.5157 (Kneser-Ney) or inference cost per item is significantly higher than label-linear (~7k Ir/item), the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning split used)
E = 32          # embedding dimension
H = 64          # hidden size
LR = 1e-3       # Adam learning rate
BATCH = 64      # minibatch size
EPOCHS = 10     # training epochs
SEED = 1        # deterministic seed
MAGIC = 0x524E4E31  # 'RNN1' in little-endian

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
    N, d = X_bytes.shape
    C = card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)
    W_xh = (rng.normal(0, 1/math.sqrt(E), (E, H))).astype(np.float32)
    W_hh = (rng.normal(0, 1/math.sqrt(H), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.normal(0, 1/math.sqrt(H), (H, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-allocate arrays for forward pass
    h_seq = np.zeros((BATCH, 16, H), np.float32)
    x_emb = np.zeros((BATCH, 16, E), np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            bsz = len(idx)
            xb = X_bytes[idx]
            yb = y[idx]

            # Forward
            # Embedding lookup
            x_emb[:bsz] = emb[xb]  # (bsz, 16, E)
            h_prev = np.zeros((bsz, H), np.float32)
            for step in range(16):
                x_t = x_emb[:bsz, step]  # (bsz, E)
                h_t = np.tanh(x_t @ W_xh + h_prev @ W_hh + b_h)
                h_seq[:bsz, step] = h_t
                h_prev = h_t
            logits = h_prev @ W_hy + b_y  # (bsz, C)

            # Loss and backward
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits = probs / bsz  # (bsz, C)

            # Gradients for output layer
            dW_hy = h_prev.T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh_next = dlogits @ W_hy.T  # (bsz, H)

            # Backprop through time
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            for step in reversed(range(16)):
                h_t = h_seq[:bsz, step]
                h_prev = h_seq[:bsz, step-1] if step > 0 else np.zeros((bsz, H), np.float32)
                x_t = x_emb[:bsz, step]
                dtanh = dh_next * (1 - h_t * h_t)  # (bsz, H)

                dW_xh += x_t.T @ dtanh
                dW_hh += h_prev.T @ dtanh
                db_h += dtanh.sum(axis=0)

                # Gradient wrt embedding input
                dx_t = dtanh @ W_xh.T  # (bsz, E)
                # Accumulate embedding gradients
                np.add.at(demb, xb[:bsz, step], dx_t)

                dh_next = dtanh @ W_hh.T

            grads = [demb, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Format: magic (u32), d, E, H, C (4xi32), then all params as float32 (little-endian)
    header = struct.pack("<I4i", MAGIC, d, E, H, C)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x524E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int d = hd[0], E = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * (256L * E + E * H + H * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *emb = p; p += 256 * E;
    const float *W_xh = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(H * sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    float *emb_vec = (float *)malloc(E * sizeof(float));
    float *tmp = (float *)malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *e = emb + byte * E;
            // emb_vec = e (E)
            // tmp = emb_vec @ W_xh  (H)
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k = 0; k < E; k++) sum += e[k] * W_xh[k * H + j];
                tmp[j] = sum;
            }
            // h_new = tanh(tmp + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = tmp[j] + b_h[j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[k * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```