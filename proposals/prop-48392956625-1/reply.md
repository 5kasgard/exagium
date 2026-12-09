```hypothesis
A small Elman RNN with byte embeddings (D=16, H=64) processes the 16-byte context sequentially, capturing long-range dependencies that n-gram models miss. The model is trained with Adam and L2 regularization on all 24k sequences. If dev accuracy ≤ 0.5157 (label‑kn), the hypothesis fails.
```

```python
"""label-rnn: Elman RNN with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyperparameters (chosen on tuning split, then fixed)
D = 16          # embedding dimension
H = 64          # hidden size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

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
    C = card["classes"]          # 65
    d = card["input"]["bytes"]   # 16

    # mapping from byte value to class index 0..64
    byte_to_idx = np.full(256, 0, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X_bytes.shape[0]

    # convert to class indices
    X = byte_to_idx[X_bytes]
    y = byte_to_idx[y_bytes]

    rng = np.random.default_rng(SEED)

    # parameters (float32)
    E = (rng.uniform(-1, 1, (C, D)) * math.sqrt(6.0 / C)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    params = [E, W_xh, W_hh, W_hy, b_h, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def softmax_cross_entropy_grad(logits, targets):
        """logits: (B, C), targets: (B,) -> grad_logits (B, C)"""
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), targets] -= 1.0
        return probs / B

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, d)
            y_batch = y[idx]          # (B,)
            B = len(idx)

            # forward pass (store activations for BPTT)
            h = np.zeros((B, H), dtype=np.float32)
            h_seq = np.zeros((B, d, H), dtype=np.float32)
            for step in range(d):
                x_emb = E[x_batch[:, step]]               # (B, D)
                h = np.tanh(x_emb @ W_xh + h @ W_hh + b_h)
                h_seq[:, step] = h
            logits = h @ W_hy + b_y                       # (B, C)

            # loss gradient
            g_logits = softmax_cross_entropy_grad(logits, y_batch)   # (B, C)

            # gradients
            g_W_hy = h_seq[:, -1].T @ g_logits                      # (H, C)
            g_b_y = g_logits.sum(axis=0)                            # (C,)
            g_h = g_logits @ W_hy.T                                 # (B, H)

            g_W_xh = np.zeros_like(W_xh)
            g_W_hh = np.zeros_like(W_hh)
            g_b_h = np.zeros_like(b_h)
            g_E = np.zeros_like(E)

            # BPTT
            for step in reversed(range(d)):
                dh = g_h * (1 - h_seq[:, step] ** 2)                # (B, H)
                g_b_h += dh.sum(axis=0)
                if step == 0:
                    h_prev = np.zeros((B, H), dtype=np.float32)
                else:
                    h_prev = h_seq[:, step - 1]
                g_W_hh += h_prev.T @ dh
                x_emb = E[x_batch[:, step]]
                g_W_xh += x_emb.T @ dh
                # accumulate embedding gradients
                for b in range(B):
                    g_E[x_batch[b, step]] += dh[b] @ W_xh.T
                # propagate to previous step
                g_h = dh @ W_hh.T

            # L2 regularization gradients
            for p, g in zip(params, [g_E, g_W_xh, g_W_hh, g_W_hy, g_b_h, g_b_y]):
                g += L2 * p

            # Adam update
            t += 1
            grads = [g_E, g_W_xh, g_W_hh, g_W_hy, g_b_h, g_b_y]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # pack weights: magic, d, D, H, C, then arrays in order
    magic = 0x524E4E  # 'RNN'
    header = struct.pack("<5i", magic, d, D, H, C)
    arrays = [E, W_xh, W_hh, W_hy, b_h, b_y]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D != 16 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)C * D + (long)D * H + (long)H * H + (long)H * C + H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += C * D;
    const float *W_xh = p; p += D * H;
    const float *W_hh = p; p += H * H;
    const float *W_hy = p; p += H * C;
    const float *b_h = p; p += H;
    const float *b_y = p;

    /* byte value -> class index (0..64), default 0 */
    unsigned char byte_to_idx[256] = {0};
    const char *classes =
        "\n !$\'&,-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    for (int i = 0; i < 65; i++) byte_to_idx[(unsigned char)classes[i]] = i;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h[H], h_new[H], x_emb[D], logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            int idx = byte_to_idx[xi[step]];
            const float *e = E + (long)idx * D;
            /* x_emb = e */
            memcpy(x_emb, e, D * sizeof(float));
            /* h_new = tanh(x_emb @ W_xh + h @ W_hh + b_h) */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < D; k2++) sum += x_emb[k2] * W_xh[(long)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[(long)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        /* logits = h @ W_hy + b_y */
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```