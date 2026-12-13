```hypothesis
Family: label-lstm (small LSTM with byte embeddings). A character-level LSTM processes the 16-byte context sequentially, learning distributed representations that capture longer-range dependencies than fixed n-grams. With 32-dim embeddings and 64 hidden units it has ~37k parameters — trainable on 24k examples. It should beat Kneser-Ney (0.5157) by generalizing across similar contexts; if it fails, the cause is likely insufficient data for recurrent modeling or optimization difficulties.
```

```python
"""label-lstm: character-level LSTM with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyperparameters
E = 32        # embedding dimension
H = 64        # LSTM hidden size
SEED = 1
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 100
L2 = 1e-5
CLIP = 5.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def lstm_forward(x_emb, W, b, h0, c0):
    """x_emb: (T, B, E), W: (4H, E+H), b: (4H,)
    returns h_T (B,H), cache for backward"""
    T, B, E = x_emb.shape
    H = b.shape[0] // 4
    h = h0.copy()
    c = c0.copy()
    # cache: list of (x_t, h_prev, c_prev, gates, c)
    cache = []
    for t in range(T):
        xh = np.concatenate([x_emb[t], h], axis=1)   # (B, E+H)
        gates = xh @ W.T + b                           # (B, 4H)
        i = sigmoid(gates[:, :H])
        f = sigmoid(gates[:, H:2*H])
        o = sigmoid(gates[:, 2*H:3*H])
        g = np.tanh(gates[:, 3*H:])
        c = f * c + i * g
        h = o * np.tanh(c)
        cache.append((xh, h, c, i, f, o, g))
    return h, cache

def lstm_backward(dh_next, dc_next, cache, W):
    """returns dW, db, dh0, dc0, and dx_emb list"""
    H = dh_next.shape[1]
    dW = np.zeros_like(W)
    db = np.zeros_like(W[0])
    dx_emb = []
    dh = dh_next
    dc = dc_next
    for t in reversed(range(len(cache))):
        xh, h, c, i, f, o, g = cache[t]
        tanh_c = np.tanh(c)
        # gradients wrt gates
        do = dh * tanh_c * o * (1 - o)
        dc += dh * o * (1 - tanh_c**2)
        di = dc * g * i * (1 - i)
        df = dc * cache[t-1][2] * f * (1 - f) if t > 0 else dc * 0 * f * (1 - f)  # c_prev is cache[t-1][2]
        dg = dc * i * (1 - g**2)
        dgates = np.concatenate([di, df, do, dg], axis=1)   # (B, 4H)
        # gradients wrt W, b, xh
        dW += dgates.T @ xh
        db += dgates.sum(axis=0)
        dxh = dgates @ W
        dx_emb.append(dxh[:, :E])
        dh = dxh[:, E:] + (dh_next if t == len(cache)-1 else 0)  # will be added in next iter
        dc = dc * f
    dx_emb.reverse()
    return dW, db, dh, dc, dx_emb

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = 256
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # initialize weights
    scale = math.sqrt(6.0 / (E + H))
    W = rng.uniform(-scale, scale, (4*H, E+H)).astype(np.float32)
    b = np.zeros(4*H, np.float32)
    W_out = rng.uniform(-math.sqrt(6.0/H), math.sqrt(6.0/H), (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    Emb = rng.uniform(-0.1, 0.1, (V, E)).astype(np.float32)

    # Adam state
    params = [W, b, W_out, b_out, Emb]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            Bsize = xb.shape[0]

            # embed: (d, B, E)
            x_emb = Emb[xb].transpose(1, 0, 2).astype(np.float32)

            # forward LSTM
            h0 = np.zeros((Bsize, H), np.float32)
            c0 = np.zeros((Bsize, H), np.float32)
            hT, cache = lstm_forward(x_emb, W, b, h0, c0)

            # output layer
            logits = hT @ W_out + b_out
            probs = softmax(logits)
            loss = -np.log(probs[np.arange(Bsize), yb] + 1e-12).mean()
            # L2 regularization
            loss += L2 * (np.sum(W*W) + np.sum(W_out*W_out) + np.sum(Emb*Emb))

            # backward output
            dlogits = probs
            dlogits[np.arange(Bsize), yb] -= 1.0
            dlogits /= Bsize
            dW_out = hT.T @ dlogits + 2*L2*W_out
            db_out = dlogits.sum(axis=0)
            dhT = dlogits @ W_out.T

            # backward LSTM
            dW, db, dh0, dc0, dx_emb_list = lstm_backward(dhT, np.zeros_like(dhT), cache, W)

            # backward embedding
            dEmb = np.zeros_like(Emb)
            for t_step, dx in enumerate(dx_emb_list):
                # dx: (B, E), xb[:, t_step] are the byte indices
                np.add.at(dEmb, xb[:, t_step], dx)

            # Adam update
            grads = [dW, db, dW_out, db_out, dEmb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                # gradient clipping
                norm = np.sqrt(np.sum(gr*gr))
                if norm > CLIP:
                    gr *= CLIP / norm
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, H, E, C, V
    header = struct.pack("<6i", 0x4C53544D, d, H, E, C, V)
    out = header
    out += Emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-lstm inference: ./infer weights.bin in.rec N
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x4C53544D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], E = hd[3], C = hd[4], V = hd[5];
    if (d != 16 || C != 65 || V != 256) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24L + 4L * ((long)V*E + (long)4*H*(E+H) + 4*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *Emb = p; p += V * E;
    const float *W   = p; p += 4L * H * (E + H);
    const float *b   = p; p += 4L * H;
    const float *Wout = p; p += (long)H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *xh = malloc((E + H) * sizeof(float));
    float *gates = malloc(4 * H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *probs = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        memset(c, 0, H * sizeof(float));

        for (int t = 0; t < d; t++) {
            // embed byte xi[t]
            const float *e = Emb + (long)xi[t] * E;
            memcpy(xh, e, E * sizeof(float));
            memcpy(xh + E, h, H * sizeof(float));

            // gates = xh * W^T + b
            for (int row = 0; row < 4*H; row++) {
                float sum = b[row];
                const float *wrow = W + (long)row * (E + H);
                for (int col = 0; col < E + H; col++) sum += xh[col] * wrow[col];
                gates[row] = sum;
            }

            // LSTM update
            for (int u = 0; u < H; u++) {
                float i_g = sigmoidf(gates[u]);
                float f_g = sigmoidf(gates[H + u]);
                float o_g = sigmoidf(gates[2*H + u]);
                float g_g = tanhf(gates[3*H + u]);
                c[u] = f_g * c[u] + i_g * g_g;
                h[u] = o_g * tanhf(c[u]);
            }
        }

        // output layer
        for (int cl = 0; cl < C; cl++) {
            float sum = bout[cl];
            for (int u = 0; u < H; u++) sum += h[u] * Wout[(long)u * C + cl];
            logits[cl] = sum;
        }

        // softmax + argmax
        float maxl = logits[0];
        for (int cl = 1; cl < C; cl++) if (logits[cl] > maxl) maxl = logits[cl];
        float sumexp = 0.0f;
        for (int cl = 0; cl < C; cl++) {
            probs[cl] = expf(logits[cl] - maxl);
            sumexp += probs[cl];
        }
        unsigned char best = 0;
        float bestp = probs[0] / sumexp;
        for (int cl = 1; cl < C; cl++) {
            float p = probs[cl] / sumexp;
            if (p > bestp) { bestp = p; best = (unsigned char)cl; }
        }
        put_rec(stdout, &best, 1);
    }

    free(h); free(c); free(xh); free(gates); free(logits); free(probs);
    if (x) free(x);
    return 0;
}
```