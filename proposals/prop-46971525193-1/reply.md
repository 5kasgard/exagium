```hypothesis
We propose "label-rnn": a small recurrent network with byte embeddings (256×32), a single tanh RNN layer (128 units), and a linear output. It processes the 16-byte context sequentially, capturing variable-length dependencies better than fixed n-grams. Distributed representations should generalize better than Kneser-Ney's count-based smoothing. If it fails to beat Kneser-Ney, it may be due to vanishing gradients over 16 steps or insufficient capacity.
```

```python
"""label-rnn: recurrent network for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embedding(256,32) -> tanh RNN(128) -> linear(65).
Adam lr=1e-3, L2=1e-5, batch=64, epochs=min(50, ceil(600000/n)).
Weights: magic 0x524E4E01, E,H,C,L; float32 arrays emb, W_xh, W_hh, b_h, W_hy, b_y."""
import json, math, struct, sys

import numpy as np

E, H, C = 32, 128, 65
L = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 600000, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == L
    assert card["classes"] == C
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    n = len(X_bytes) // L
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, L)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    assert y.shape == (n,)
    rng = np.random.default_rng(SEED)

    # Xavier initialization
    scale_emb = math.sqrt(3.0 / E)
    emb = rng.uniform(-scale_emb, scale_emb, (256, E)).astype(np.float32)
    scale_xh = math.sqrt(6.0 / (E + H))
    W_xh = rng.uniform(-scale_xh, scale_xh, (E, H)).astype(np.float32)
    scale_hh = math.sqrt(6.0 / (H + H))
    W_hh = rng.uniform(-scale_hh, scale_hh, (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    scale_hy = math.sqrt(6.0 / (H + C))
    W_hy = rng.uniform(-scale_hy, scale_hy, (H, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    shapes = [p.shape for p in params]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, L)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            emb_x = emb[xb]      # (B, L, E)
            h_seq = np.zeros((B, L, H), np.float32)
            h = np.zeros((B, H), np.float32)
            for t_step in range(L):
                # h = tanh(emb_x @ W_xh + h @ W_hh + b_h)
                h = np.tanh(emb_x[:, t_step] @ W_xh + h @ W_hh + b_h)
                h_seq[:, t_step] = h
            logits = h @ W_hy + b_y  # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)  # (B, C)

            # Gradients for output layer
            dW_hy = h_seq[:, -1].T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T  # (B, H)

            # Backprop through time
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            d_emb = np.zeros_like(emb)

            for t_step in reversed(range(L)):
                h_t = h_seq[:, t_step]
                dtanh = dh * (1.0 - h_t * h_t)  # (B, H)
                db_h += dtanh.sum(axis=0)
                dW_xh += emb_x[:, t_step].T @ dtanh
                h_prev = h_seq[:, t_step - 1] if t_step > 0 else np.zeros((B, H), np.float32)
                dW_hh += h_prev.T @ dtanh
                # embedding gradient
                np.add.at(d_emb, xb[:, t_step], dtanh @ W_xh.T)
                dh = dtanh @ W_hh.T

            # Add L2 regularization
            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh
            dW_hy += L2 * W_hy

            grads = [d_emb, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1.0 - 0.9 ** t)
                v_hat = v[i] / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x524E4E01  # 'RNN1'
    header = struct.pack("<5i", magic, E, H, C, L)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        for p in params:
            f.write(p.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x524E4E01) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], L = hd[4];
    if (E <= 0 || H <= 0 || C <= 0 || C > 256 || L != 16) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)256 * E * 4 +
        (size_t)E * H * 4 +
        (size_t)H * H * 4 +
        (size_t)H * 4 +
        (size_t)H * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *W_xh = emb + 256 * E;
    const float *W_hh = W_xh + (size_t)E * H;
    const float *b_h = W_hh + (size_t)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        memset(h, 0, sizeof(float) * H);
        for (int t = 0; t < L; t++) {
            unsigned char byte = xi[t];
            const float *e = emb + byte * E;
            // h_new = tanh(e*W_xh + h*W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_xh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            float *tmp = h; h = h_new; h_new = tmp;
        }
        // logits = h * W_hy + b_y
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