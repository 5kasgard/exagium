```hypothesis
A small recurrent neural network (label-rnn) processes the 16-byte context sequentially with shared parameters, capturing long-range dependencies that n-grams and feedforward models miss. An embedding layer (256→32) compresses the input alphabet, a single tanh RNN layer (hidden=128) integrates information across positions, and a linear output layer predicts the next character. Trained with Adam on all 24k sequences (fixed seed, deterministic), it should exceed the interpolated Kneser-Ney baseline (dev 0.5157) because the RNN learns position-invariant sequential patterns (e.g., "the " → ' ') while generalizing across similar contexts via embeddings. If dev accuracy ≤ 0.5157, the hypothesis fails.
```
```python
"""label-rnn: small RNN for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: embed(256→32) → RNN(tanh, 128) → linear(128→65).
Weights file: magic 0x524E4E31, int32 d,E,H,C; float32 arrays in order:
  emb[256][E], W_xh[E][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]."""
import json, math, struct, sys

import numpy as np

E, H = 32, 128
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (batch, C)."""
    max_log = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_log)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Xavier initialization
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

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # Forward pass: store hidden states for BPTT
            h_seq = np.zeros((bsz, d + 1, H), np.float32)  # h_seq[:,0] = 0
            for step in range(d):
                x_t = xb[:, step]                     # (bsz,)
                e_t = emb[x_t]                        # (bsz, E)
                h_prev = h_seq[:, step]               # (bsz, H)
                h_seq[:, step + 1] = np.tanh(e_t @ W_xh + h_prev @ W_hh + b_h)

            h_final = h_seq[:, d]                     # (bsz, H)
            logits = h_final @ W_hy + b_y             # (bsz, C)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (bsz, C)

            # Gradients for output layer
            g_W_hy = h_final.T @ g_logits + L2 * W_hy
            g_b_y = g_logits.sum(axis=0)

            # Backprop through time
            g_h_next = g_logits @ W_hy.T              # (bsz, H)
            g_emb = np.zeros_like(emb)
            g_W_xh = np.zeros_like(W_xh)
            g_W_hh = np.zeros_like(W_hh)
            g_b_h = np.zeros_like(b_h)

            for step in reversed(range(d)):
                h_t = h_seq[:, step + 1]              # (bsz, H)
                h_prev = h_seq[:, step]               # (bsz, H)
                x_t = xb[:, step]                     # (bsz,)
                # tanh derivative
                g_pre = g_h_next * (1 - h_t * h_t)    # (bsz, H)
                # gradients for this step
                g_b_h += g_pre.sum(axis=0)
                g_W_hh += h_prev.T @ g_pre
                g_W_xh += emb[x_t].T @ g_pre
                np.add.at(g_emb, x_t, g_pre @ W_xh.T)
                # propagate to previous hidden
                g_h_next = g_pre @ W_hh.T

            # Add L2 to recurrent weights
            g_W_xh += L2 * W_xh
            g_W_hh += L2 * W_hh

            grads = [g_emb, g_W_xh, g_W_hh, g_b_h, g_W_hy, g_b_y]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<4i", magic, d, E, H, C)
    arrays = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_xh = p; p += (long)E * H;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int kk = 0; kk < E; kk++) sum += e[kk] * W_xh[kk * H + j];
                for (int kk = 0; kk < H; kk++) sum += h[kk] * W_hh[kk * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }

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