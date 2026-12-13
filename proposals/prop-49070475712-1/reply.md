```hypothesis
Family: label-lstm — a single-layer LSTM with byte embeddings. Character-level language modeling benefits from sequential state and gated memory; the 16-byte context is processed step-by-step so the model can weight relevant history. Beats Kneser-Ney (0.5157) by learning distributed representations and long-range dependencies. Failure: dev accuracy ≤ 0.5157.
```
```python
"""label-lstm: single-layer LSTM with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters
E = 16          # embedding dim
H = 32          # LSTM hidden size
BATCH = 128
LR = 1e-3
L2 = 1e-5
EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def lstm_forward(x, h, c, Wx, Wh, b):
    # x: (B, E), h: (B, H), c: (B, H)
    gates = x @ Wx + h @ Wh + b          # (B, 4H)
    i, f, g, o = np.split(gates, 4, axis=1)
    i, f, o = sigmoid(i), sigmoid(f), sigmoid(o)
    g = np.tanh(g)
    c = f * c + i * g
    h = o * np.tanh(c)
    return h, c, (i, f, g, o)

def lstm_backward(dh_next, dc_next, cache, x, h_prev, c_prev, Wx, Wh):
    # cache: (i, f, g, o, c, h)
    i, f, g, o, c, h = cache
    tanh_c = np.tanh(c)
    # output gate
    do = dh_next * tanh_c * o * (1 - o)
    # cell state
    dc = dh_next * o * (1 - tanh_c**2) + dc_next
    # input gate
    di = dc * g * i * (1 - i)
    # forget gate
    df = dc * c_prev * f * (1 - f)
    # candidate
    dg = dc * i * (1 - g**2)
    dgates = np.concatenate([di, df, dg, do], axis=1)   # (B, 4H)
    # gradients wrt parameters
    dWx = x.T @ dgates
    dWh = h_prev.T @ dgates
    db = dgates.sum(axis=0)
    # gradients wrt inputs
    dx = dgates @ Wx.T
    dh_prev = dgates @ Wh.T
    dc_prev = dc * f
    return dx, dh_prev, dc_prev, dWx, dWh, db

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    V = 256                             # byte vocabulary

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 1, (V, E)) / math.sqrt(E)).astype(np.float32)
    Wx = (rng.normal(0, 1, (E, 4*H)) / math.sqrt(E)).astype(np.float32)
    Wh = (rng.normal(0, 1, (H, 4*H)) / math.sqrt(H)).astype(np.float32)
    b  = np.zeros(4*H, np.float32)
    Wout = (rng.normal(0, 1, (H, C)) / math.sqrt(H)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wx, Wh, b, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    idx = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, N, BATCH):
            batch_idx = idx[s:s+BATCH]
            xb = X[batch_idx]          # (B, d)
            yb = y[batch_idx]
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            c = np.zeros((B, H), np.float32)
            caches = []
            for step in range(d):
                x_emb = emb[xb[:, step]]            # (B, E)
                h, c, cache = lstm_forward(x_emb, h, c, Wx, Wh, b)
                caches.append((x_emb, h, c, cache))

            # output logits
            logits = h @ Wout + bout                # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # loss gradient
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # backward output layer
            dWout = h.T @ dlogits + L2 * Wout
            dbout = dlogits.sum(axis=0)
            dh = dlogits @ Wout.T

            # backward LSTM through time
            dc_next = np.zeros((B, H), np.float32)
            dWx = np.zeros_like(Wx)
            dWh = np.zeros_like(Wh)
            db  = np.zeros_like(b)
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                x_emb, h_prev, c_prev, cache = caches[step]
                i, f, g, o = cache[3], cache[1], cache[2], cache[0]  # order in forward: i,f,g,o
                # Actually cache is (i,f,g,o) from forward; we stored (i,f,g,o) as cache[3]? Let's fix:
                # In forward we returned (i, f, g, o) as the fourth element of tuple.
                # So cache = (i, f, g, o)
                i, f, g, o = cache
                dh_next = dh
                # recompute c for this step
                c_step = f * c_prev + i * g
                # backward
                dx_emb, dh, dc_next, dWx_step, dWh_step, db_step = lstm_backward(
                    dh_next, dc_next, (i, f, g, o, c_step, h), x_emb,
                    h_prev if step > 0 else np.zeros((B, H), np.float32),
                    c_prev, Wx, Wh)
                dWx += dWx_step
                dWh += dWh_step
                db  += db_step
                demb[xb[:, step]] += dx_emb

            dWx += L2 * Wx
            dWh += L2 * Wh

            # Adam update
            t += 1
            grads = [demb, dWx, dWh, db, dWout, dbout]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    # format: magic, d, E, H, C, then embeddings (V*E), Wx (E*4H), Wh (H*4H), b (4H), Wout (H*C), bout (C)
    magic = 0x4D54534C  # "LSTM" little-endian
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += Wx.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-lstm inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanh(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4D54534C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E != 16 || H != 32) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + 256 * E * 4
        + E * 4 * H * 4
        + H * 4 * H * 4
        + 4 * H * 4
        + H * C * 4
        + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wx = p; p += E * 4 * H;
    const float *Wh = p; p += H * 4 * H;
    const float *b  = p; p += 4 * H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *gates = malloc(4 * H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        memset(c, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // gates = e @ Wx + h @ Wh + b
            for (int j = 0; j < 4*H; j++) {
                float sum = b[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wx[k2 * 4*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Wh[k2 * 4*H + j];
                gates[j] = sum;
            }
            // split gates
            float *gi = gates;
            float *gf = gates + H;
            float *gg = gates + 2*H;
            float *go = gates + 3*H;
            for (int j = 0; j < H; j++) {
                float i_g = sigmoidf(gi[j]);
                float f_g = sigmoidf(gf[j]);
                float g_g = tanhf(gg[j]);
                float o_g = sigmoidf(go[j]);
                c[j] = f_g * c[j] + i_g * g_g;
                h[j] = o_g * tanhf(c[j]);
            }
        }
        // logits = h @ Wout + bout
        for (int j = 0; j < C; j++) {
            float sum = bout[j];
            for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Wout[k2 * C + j];
            logits[j] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```