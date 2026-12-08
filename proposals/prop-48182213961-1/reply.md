```hypothesis
A small recurrent network with learned character embeddings (label-rnn) can model sequential dependencies in the 16-byte context more effectively than n-gram smoothing. By sharing embedding parameters across positions and using a hidden state, it generalizes across similar character patterns, which is crucial for the tiny 24k-example tinyshakespeare training set. If it fails to beat Kneser-Ney (0.5157), it will likely overfit or underfit, yielding accuracy near the linear baseline (~0.34).
```

```python
"""label-rnn: single-layer vanilla RNN with character embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Weights format: magic 0x524E4E, int32 E,H,C,d; float32 embed[256*E], W_xh[E*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]."""
import json, math, struct, sys

import numpy as np

E, H, C = 32, 64, 65
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Xavier init
    embed = rng.normal(0, math.sqrt(1.0 / E), (256, E)).astype(np.float32)
    W_xh = rng.normal(0, math.sqrt(1.0 / E), (E, H)).astype(np.float32)
    W_hh = rng.normal(0, math.sqrt(1.0 / H), (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = rng.normal(0, math.sqrt(1.0 / H), (H, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = xb.shape[0]

            # Forward
            h = np.zeros((B, H), np.float32)
            hs = [h.copy()]
            for t_step in range(d):
                x_emb = embed[xb[:, t_step]]  # (B, E)
                h = np.tanh(x_emb @ W_xh + h @ W_hh + b_h)
                hs.append(h.copy())
            logits = h @ W_hy + b_y

            # Loss & output grad
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backward
            dW_hy = hs[-1].T @ dlogits
            db_y = dlogits.sum(0)
            dh = dlogits @ W_hy.T

            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            dembed = np.zeros_like(embed)

            for t_step in reversed(range(d)):
                dtanh = dh * (1 - hs[t_step + 1] ** 2)  # (B, H)
                db_h += dtanh.sum(0)
                dW_hh += hs[t_step].T @ dtanh
                x_emb = embed[xb[:, t_step]]
                dW_xh += x_emb.T @ dtanh
                dembed_x = dtanh @ W_xh.T
                np.add.at(dembed, xb[:, t_step], dembed_x)
                dh = dtanh @ W_hh.T

            # Add L2 and average
            grads = [dembed / B, dW_xh / B, dW_hh / B, db_h / B, dW_hy / B, db_y / B]
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x524E4E, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W_xh.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 16 || hd[0] != 0x524E4E) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = 16;
    long expected = 16 + 4L * (256L * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 4);
    const float *W_xh = embed + 256L * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *x_emb = embed + (long)xi[t] * E;
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_xh[(long)e * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[(long)k * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```