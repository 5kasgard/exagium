```hypothesis
A small Elman RNN with learned character embeddings (D=32, H=64) processes the 16-byte context sequentially, capturing positional and long-range dependencies that n-gram and feedforward models miss. With ~18k parameters it trains fast on 24k sequences and runs in microseconds per item. If dev accuracy does not exceed label-kn's 0.5157, the task is too data-limited for neural sequential models or the RNN is too simple.
```
```python
"""Elman RNN with embeddings for next-char prediction (16-byte context, 65 classes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: int32 magic 0x524E4E31, d, D, H, C; float32 E[256*D], W_xh[H*D], W_hh[H*H], b_h[H], W_hy[C*H], b_y[C]."""
import json, math, struct, sys

import numpy as np

D, H = 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Xavier init
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (H, D)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [E, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_cross_entropy_grad(logits, targets):
        # logits: (B, C), targets: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), targets] -= 1.0
        return (probs / B).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward pass, store h and pre-tanh a for BPTT
            h_list = [np.zeros((B, H), np.float32)]
            a_list = []
            for t_step in range(d):
                x_t = xb[:, t_step]                 # (B,)
                e_t = E[x_t]                        # (B, D)
                a = e_t @ W_xh.T + h_list[-1] @ W_hh.T + b_h  # (B, H)
                a_list.append(a)
                h_list.append(np.tanh(a))

            logits = h_list[-1] @ W_hy.T + b_y      # (B, C)
            dlogits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Gradients for output layer
            dW_hy = dlogits.T @ h_list[-1] + L2 * W_hy
            db_y = dlogits.sum(axis=0)

            # Backprop through time
            dh = dlogits @ W_hy                     # (B, H)
            dE = np.zeros_like(E)
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)

            for t_step in reversed(range(d)):
                a = a_list[t_step]
                h_prev = h_list[t_step]
                x_t = xb[:, t_step]
                e_t = E[x_t]

                da = dh * (1.0 - np.tanh(a) ** 2)   # (B, H)

                # Embedding gradient
                np.add.at(dE, x_t, da @ W_xh)
                dW_xh += da.T @ e_t + L2 * W_xh
                dW_hh += da.T @ h_prev + L2 * W_hh
                db_h += da.sum(axis=0)

                dh = da @ W_hh

            grads = [dE, dW_xh, dW_hh, db_h, dW_hy, db_y]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", 0x524E4E31, d, D, H, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Elman RNN inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + 4L * (256L * D + (long)H * D + (long)H * H + H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256 * D;
    const float *W_xh = p; p += (long)H * D;
    const float *W_hh = p; p += (long)H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += (long)C * H;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *e = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e_row = E + (long)xi[t] * D;
            memcpy(e, e_row, D * sizeof(float));
            /* h_new = tanh( W_xh * e + W_hh * h + b_h ) */
            for (int u = 0; u < H; u++) {
                float sum = b_h[u];
                const float *wxh = W_xh + (long)u * D;
                for (int v = 0; v < D; v++) sum += wxh[v] * e[v];
                const float *whh = W_hh + (long)u * H;
                for (int v = 0; v < H; v++) sum += whh[v] * h[v];
                h_new[u] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        /* logits = W_hy * h + b_y */
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            const float *why = W_hy + (long)c * H;
            for (int u = 0; u < H; u++) sum += why[u] * h[u];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```