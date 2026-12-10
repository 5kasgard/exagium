```hypothesis
A small Elman RNN with byte embeddings (32-d), a single tanh hidden layer (64 units), and a softmax output.
Processing the 16-byte context sequentially captures longer-range dependencies better than fixed-order n-grams.
The compact size (≈18k parameters) keeps inference fast. If dev accuracy ≤ 0.5157, the RNN fails to beat Kneser-Ney.
```

```python
"""label-rnn: Elman RNN with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

EMB_SIZE = 32
HIDDEN_SIZE = 64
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
    ctx_len = card["input"]["bytes"]          # 16
    classes = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (256, EMB_SIZE)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (EMB_SIZE, HIDDEN_SIZE)) * math.sqrt(6.0 / EMB_SIZE)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (HIDDEN_SIZE, HIDDEN_SIZE)) * math.sqrt(6.0 / HIDDEN_SIZE)).astype(np.float32)
    b_h = np.zeros(HIDDEN_SIZE, np.float32)
    W_hy = (rng.uniform(-1, 1, (HIDDEN_SIZE, classes)) * math.sqrt(6.0 / HIDDEN_SIZE)).astype(np.float32)
    b_y = np.zeros(classes, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward pass - store hidden states for BPTT
            h = np.zeros((B, HIDDEN_SIZE), np.float32)
            hs = np.zeros((B, ctx_len + 1, HIDDEN_SIZE), np.float32)  # hs[:,0] = 0
            for step in range(ctx_len):
                e = emb[xb[:, step]]                     # (B, EMB)
                pre = e @ W_xh + h @ W_hh + b_h          # (B, HID)
                h = np.tanh(pre)
                hs[:, step + 1] = h

            # output logits
            logits = h @ W_hy + b_y                      # (B, C)
            # softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # gradients
            g_W_hy = hs[:, -1].T @ grad_logits + L2 * W_hy
            g_b_y = grad_logits.sum(axis=0)
            g_h = grad_logits @ W_hy.T                    # (B, HID)

            # BPTT through time steps
            g_W_xh = np.zeros_like(W_xh)
            g_W_hh = np.zeros_like(W_hh)
            g_b_h = np.zeros_like(b_h)
            g_emb = np.zeros_like(emb)

            for step in reversed(range(ctx_len)):
                h_t = hs[:, step + 1]                     # (B, HID)
                h_prev = hs[:, step]                      # (B, HID)
                # tanh derivative
                g_pre = g_h * (1.0 - h_t * h_t)           # (B, HID)
                # input embedding gradient
                x_t = xb[:, step]                         # (B,)
                e_t = emb[x_t]                            # (B, EMB)
                g_W_xh += e_t.T @ g_pre
                # recurrent gradients
                g_W_hh += h_prev.T @ g_pre
                g_b_h += g_pre.sum(axis=0)
                # propagate to previous hidden state
                g_h = g_pre @ W_hh.T
                # accumulate embedding gradients
                np.add.at(g_emb, x_t, g_pre @ W_xh.T)

            grads = [g_emb, g_W_xh, g_W_hh, g_b_h, g_W_hy, g_b_y]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, ctx_len, emb_size, hidden_size, classes
    magic = 0x524E4E01  # "RNN\1"
    header = struct.pack("<5i", magic, ctx_len, EMB_SIZE, HIDDEN_SIZE, classes)
    body = (emb.astype("<f4").tobytes() +
            W_xh.astype("<f4").tobytes() +
            W_hh.astype("<f4").tobytes() +
            b_h.astype("<f4").tobytes() +
            W_hy.astype("<f4").tobytes() +
            b_y.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int ctx_len = (int)hd[1], emb_size = (int)hd[2], hidden_size = (int)hd[3], classes = (int)hd[4];
    if (ctx_len != 16 || classes != 65 || emb_size != 32 || hidden_size != 64) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    size_t expected = 20 +
        256 * emb_size * 4 +
        emb_size * hidden_size * 4 +
        hidden_size * hidden_size * 4 +
        hidden_size * 4 +
        hidden_size * classes * 4 +
        classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * emb_size;
    const float *W_xh = p; p += emb_size * hidden_size;
    const float *W_hh = p; p += hidden_size * hidden_size;
    const float *b_h = p; p += hidden_size;
    const float *W_hy = p; p += hidden_size * classes;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden_size, sizeof(float));
    float *h_new = malloc(hidden_size * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)ctx_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx_len); return 3; }

        memset(h, 0, hidden_size * sizeof(float));
        for (int step = 0; step < ctx_len; step++) {
            const float *e = emb + xi[step] * emb_size;
            // h_new = tanh(e @ W_xh + h @ W_hh + b_h)
            for (int j = 0; j < hidden_size; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < emb_size; k2++) sum += e[k2] * W_xh[k2 * hidden_size + j];
                for (int k2 = 0; k2 < hidden_size; k2++) sum += h[k2] * W_hh[k2 * hidden_size + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, hidden_size * sizeof(float));
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < classes; c++) {
            float sum = b_y[c];
            for (int j = 0; j < hidden_size; j++) sum += h[j] * W_hy[j * classes + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```