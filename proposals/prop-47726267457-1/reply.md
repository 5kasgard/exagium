```hypothesis
Family: label-lstm (single-layer LSTM with byte embeddings). The 16-byte context is a short character sequence; an LSTM can model positional dependencies and long-range interactions better than fixed-window n-grams or shallow MLPs, potentially surpassing Kneser-Ney's 51.6% dev accuracy. If dev accuracy stays ≤0.5157, the hypothesis fails.
```

```python
"""label-lstm: single-layer LSTM with byte embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Weights format (little-endian):
  magic (int32) = 0x4C53544D ('LSTM')
  d (int32) = 16, E (int32) = 32, H (int32) = 64, C (int32) = 65
  embed  [256, E] float32
  W_ih   [E, 4*H] float32
  W_hh   [H, 4*H] float32
  b_ih   [4*H]    float32
  b_hh   [4*H]    float32
  W_out  [H, C]   float32
  b_out  [C]      float32
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 32          # embedding size
H = 64          # hidden size
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 10
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def lstm_step(x, h, c, W_ih, W_hh, b_ih, b_hh):
    # x: [B, E], h: [B, H], c: [B, H]
    gates = x @ W_ih + h @ W_hh + b_ih + b_hh  # [B, 4H]
    i = sigmoid(gates[:, 0:H])
    f = sigmoid(gates[:, H:2*H])
    g = np.tanh(gates[:, 2*H:3*H])
    o = sigmoid(gates[:, 3*H:4*H])
    c = f * c + i * g
    h = o * np.tanh(c)
    return h, c

def softmax_cross_entropy(logits, y):
    # logits: [B, C], y: [B]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    probs[np.arange(len(y)), y] -= 1.0
    grad = probs / len(y)
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65

    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W_ih = (rng.normal(0, math.sqrt(2.0 / (E + 4*H)), (E, 4*H))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / (H + 4*H)), (H, 4*H))).astype(np.float32)
    b_ih = np.zeros(4*H, np.float32)
    b_hh = np.zeros(4*H, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [embed, W_ih, W_hh, b_ih, b_hh, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]  # [B, 16]
            yb = y[idx]
            B = xb.shape[0]

            # Forward
            h = np.zeros((B, H), np.float32)
            c = np.zeros((B, H), np.float32)
            # Store intermediate for backward
            xs = []
            hs = [h.copy()]
            cs = [c.copy()]
            gates_list = []
            for step in range(16):
                x_emb = embed[xb[:, step]]  # [B, E]
                xs.append(x_emb)
                gates = x_emb @ W_ih + h @ W_hh + b_ih + b_hh
                gates_list.append(gates)
                i_g = sigmoid(gates[:, 0:H])
                f_g = sigmoid(gates[:, H:2*H])
                g_g = np.tanh(gates[:, 2*H:3*H])
                o_g = sigmoid(gates[:, 3*H:4*H])
                c = f_g * c + i_g * g_g
                h = o_g * np.tanh(c)
                hs.append(h.copy())
                cs.append(c.copy())

            logits = h @ W_out + b_out
            loss, dlogits = softmax_cross_entropy(logits, yb)
            # L2 regularization
            loss += L2 * sum((p*p).sum() for p in params)

            # Backward
            dW_out = hs[-1].T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T
            dc = np.zeros((B, H), np.float32)

            dW_ih = np.zeros_like(W_ih)
            dW_hh = np.zeros_like(W_hh)
            db_ih = np.zeros_like(b_ih)
            db_hh = np.zeros_like(b_hh)
            dembed = np.zeros_like(embed)

            for step in reversed(range(16)):
                h_prev = hs[step]
                c_prev = cs[step]
                c_cur = cs[step+1]
                h_cur = hs[step+1]
                gates = gates_list[step]
                i_g = sigmoid(gates[:, 0:H])
                f_g = sigmoid(gates[:, H:2*H])
                g_g = np.tanh(gates[:, 2*H:3*H])
                o_g = sigmoid(gates[:, 3*H:4*H])

                # dh and dc from above
                do = dh * np.tanh(c_cur) * o_g * (1 - o_g)
                dc += dh * o_g * (1 - np.tanh(c_cur)**2)
                di = dc * g_g * i_g * (1 - i_g)
                df = dc * c_prev * f_g * (1 - f_g)
                dg = dc * i_g * (1 - g_g**2)
                dc = dc * f_g  # propagate to previous cell

                dgates = np.concatenate([di, df, dg, do], axis=1)  # [B, 4H]
                x_emb = xs[step]
                dW_ih += x_emb.T @ dgates
                dW_hh += h_prev.T @ dgates
                db_ih += dgates.sum(axis=0)
                db_hh += dgates.sum(axis=0)
                dembed[xb[:, step]] += dgates @ W_ih.T
                dh = dgates @ W_hh.T

            # Add L2 gradients
            grads = [dembed, dW_ih, dW_hh, db_ih, db_hh, dW_out, db_out]
            for i, p in enumerate(params):
                grads[i] += 2 * L2 * p

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x4C53544D
    header = struct.pack("<5i", magic, d, E, H, C)
    out = header
    out += embed.astype("<f4").tobytes()
    out += W_ih.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_ih.astype("<f4").tobytes()
    out += b_hh.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-lstm inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: see train.py. */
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4C53544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L * 256 * E
        + 4L * E * 4 * H
        + 4L * H * 4 * H
        + 4L * 4 * H
        + 4L * 4 * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * E;
    const float *W_ih = p; p += E * 4 * H;
    const float *W_hh = p; p += H * 4 * H;
    const float *b_ih = p; p += 4 * H;
    const float *b_hh = p; p += 4 * H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *gates = malloc(4 * H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        memset(c, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *e = embed + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));
            // gates = x_emb @ W_ih + h @ W_hh + b_ih + b_hh
            for (int j = 0; j < 4*H; j++) gates[j] = b_ih[j] + b_hh[j];
            for (int u = 0; u < E; u++) if (x_emb[u] != 0.0f) {
                float xu = x_emb[u];
                const float *w = W_ih + u * 4 * H;
                for (int j = 0; j < 4*H; j++) gates[j] += xu * w[j];
            }
            for (int u = 0; u < H; u++) if (h[u] != 0.0f) {
                float hu = h[u];
                const float *w = W_hh + u * 4 * H;
                for (int j = 0; j < 4*H; j++) gates[j] += hu * w[j];
            }
            // LSTM update
            for (int u = 0; u < H; u++) {
                float i_g = sigmoidf(gates[u]);
                float f_g = sigmoidf(gates[H + u]);
                float g_g = tanhf(gates[2*H + u]);
                float o_g = sigmoidf(gates[3*H + u]);
                c[u] = f_g * c[u] + i_g * g_g;
                h[u] = o_g * tanhf(c[u]);
            }
        }
        // Output layer
        for (int j = 0; j < C; j++) logits[j] = b_out[j];
        for (int u = 0; u < H; u++) if (h[u] != 0.0f) {
            float hu = h[u];
            const float *w = W_out + u * C;
            for (int j = 0; j < C; j++) logits[j] += hu * w[j];
        }
        // Argmax
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```