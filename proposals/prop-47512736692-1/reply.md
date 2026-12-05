```hypothesis
A small LSTM with byte embeddings (E=16, H=64) captures sequential dependencies better than fixed-order n-grams. The 16-byte context is enough for the LSTM to learn cross-character patterns that Kneser-Ney misses, while the tiny hidden size keeps inference fast. If dev accuracy stays below 0.5157, the model is either under-trained or too small for the task.
```

```python
"""LSTM next-char: embed(256→16) → LSTM(64) → linear(65). Deterministic, single-thread, numpy only.
Weights layout (little-endian float32):
  magic=0x4C53544D, d=16, E=16, H=64, C=65
  emb[256*E]
  W_i[E*H], W_f[E*H], W_o[E*H], W_g[E*H]
  U_i[H*H], U_f[H*H], U_o[H*H], U_g[H*H]
  b_i[H], b_f[H], b_o[H], b_g[H]
  W_out[H*C], b_out[C]"""
import json, math, struct, sys

import numpy as np

E, H, C = 16, 64, 65
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 600000, 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lstm_forward(x, h0, c0, params):
    """x: (T, B, E), returns (h, c, cache) where cache holds intermediates for backward."""
    W_i, W_f, W_o, W_g, U_i, U_f, U_o, U_g, b_i, b_f, b_o, b_g = params
    T, B, _ = x.shape
    h = np.zeros((T, B, H), np.float32)
    c = np.zeros((T, B, H), np.float32)
    gates = np.zeros((T, B, 4, H), np.float32)  # i, f, o, g
    ht, ct = h0, c0
    for t in range(T):
        xt = x[t]  # (B, E)
        # (B, H) = (B, E) @ (E, H) + (B, H) @ (H, H) + (H,)
        ig = xt @ W_i + ht @ U_i + b_i
        fg = xt @ W_f + ht @ U_f + b_f
        og = xt @ W_o + ht @ U_o + b_o
        gg = xt @ W_g + ht @ U_g + b_g
        it = sigmoid(ig)
        ft = sigmoid(fg)
        ot = sigmoid(og)
        gt = np.tanh(gg)
        ct = ft * ct + it * gt
        ht = ot * np.tanh(ct)
        h[t] = ht
        c[t] = ct
        gates[t, :, 0] = it
        gates[t, :, 1] = ft
        gates[t, :, 2] = ot
        gates[t, :, 3] = gt
    return h, c, gates


def lstm_backward(dh_next, dc_next, x, h, c, gates, params):
    """Backward through time. Returns gradients for params and dh0, dc0."""
    W_i, W_f, W_o, W_g, U_i, U_f, U_o, U_g, b_i, b_f, b_o, b_g = params
    T, B, _ = x.shape
    dW_i = np.zeros_like(W_i)
    dW_f = np.zeros_like(W_f)
    dW_o = np.zeros_like(W_o)
    dW_g = np.zeros_like(W_g)
    dU_i = np.zeros_like(U_i)
    dU_f = np.zeros_like(U_f)
    dU_o = np.zeros_like(U_o)
    dU_g = np.zeros_like(U_g)
    db_i = np.zeros_like(b_i)
    db_f = np.zeros_like(b_f)
    db_o = np.zeros_like(b_o)
    db_g = np.zeros_like(b_g)
    dx = np.zeros_like(x)
    dh_prev = np.zeros((B, H), np.float32)
    dc_prev = np.zeros((B, H), np.float32)
    for t in reversed(range(T)):
        dh = dh_next[t] + dh_prev
        dc = dc_next[t] + dc_prev
        it, ft, ot, gt = gates[t, :, 0], gates[t, :, 1], gates[t, :, 2], gates[t, :, 3]
        ct = c[t]
        c_prev = c[t - 1] if t > 0 else np.zeros((B, H), np.float32)
        h_prev = h[t - 1] if t > 0 else np.zeros((B, H), np.float32)
        xt = x[t]
        tanh_ct = np.tanh(ct)
        # output gate
        dot = dh * tanh_ct * ot * (1 - ot)
        # cell state
        dc += dh * ot * (1 - tanh_ct ** 2)
        dit = dc * gt * it * (1 - it)
        dft = dc * c_prev * ft * (1 - ft)
        dgt = dc * it * (1 - gt ** 2)
        # parameter grads
        dW_i += xt.T @ dit
        dW_f += xt.T @ dft
        dW_o += xt.T @ dot
        dW_g += xt.T @ dgt
        dU_i += h_prev.T @ dit
        dU_f += h_prev.T @ dft
        dU_o += h_prev.T @ dot
        dU_g += h_prev.T @ dgt
        db_i += dit.sum(0)
        db_f += dft.sum(0)
        db_o += dot.sum(0)
        db_g += dgt.sum(0)
        # dx, dh_prev, dc_prev
        dx[t] = dit @ W_i.T + dft @ W_f.T + dot @ W_o.T + dgt @ W_g.T
        dh_prev = dit @ U_i.T + dft @ U_f.T + dot @ U_o.T + dgt @ U_g.T
        dc_prev = dc * ft
    return (dW_i, dW_f, dW_o, dW_g, dU_i, dU_f, dU_o, dU_g,
            db_i, db_f, db_o, db_g), dx, dh_prev, dc_prev


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16 and card["classes"] == 65
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    scale = math.sqrt(2.0 / (E + H))
    W_i = (rng.normal(0, scale, (E, H))).astype(np.float32)
    W_f = (rng.normal(0, scale, (E, H))).astype(np.float32)
    W_o = (rng.normal(0, scale, (E, H))).astype(np.float32)
    W_g = (rng.normal(0, scale, (E, H))).astype(np.float32)
    scale_h = math.sqrt(2.0 / (H + H))
    U_i = (rng.normal(0, scale_h, (H, H))).astype(np.float32)
    U_f = (rng.normal(0, scale_h, (H, H))).astype(np.float32)
    U_o = (rng.normal(0, scale_h, (H, H))).astype(np.float32)
    U_g = (rng.normal(0, scale_h, (H, H))).astype(np.float32)
    b_i = np.zeros(H, np.float32)
    b_f = np.zeros(H, np.float32)
    b_o = np.zeros(H, np.float32)
    b_g = np.zeros(H, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    lstm_params = [W_i, W_f, W_o, W_g, U_i, U_f, U_o, U_g, b_i, b_f, b_o, b_g]
    out_params = [W_out, b_out]
    all_params = lstm_params + out_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in all_params]
    t_step = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]  # (B, 16)
            yb = y[idx]        # (B,)
            B = len(idx)
            # embed
            x_emb = emb[xb]    # (B, 16, E) -> need (T, B, E)
            x_emb = x_emb.transpose(1, 0, 2)  # (16, B, E)
            # forward LSTM
            h0 = np.zeros((B, H), np.float32)
            c0 = np.zeros((B, H), np.float32)
            h, c, gates = lstm_forward(x_emb, h0, c0, lstm_params)
            # output layer
            logits = h[-1] @ W_out + b_out  # (B, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)
            # output layer grads
            dW_out = h[-1].T @ dlogits + L2 * W_out
            db_out = dlogits.sum(0)
            dh_next = np.zeros((16, B, H), np.float32)
            dh_next[-1] = dlogits @ W_out.T
            dc_next = np.zeros((16, B, H), np.float32)
            # LSTM backward
            (dW_i, dW_f, dW_o, dW_g,
             dU_i, dU_f, dU_o, dU_g,
             db_i, db_f, db_o, db_g), dx_emb, _, _ = lstm_backward(
                dh_next, dc_next, x_emb, h, c, gates, lstm_params)
            # embedding grads
            demb = np.zeros_like(emb)
            # dx_emb is (16, B, E), xb is (B, 16)
            for t in range(16):
                np.add.at(demb, xb[:, t], dx_emb[t])
            # Adam update
            grads = [dW_i, dW_f, dW_o, dW_g,
                     dU_i, dU_f, dU_o, dU_g,
                     db_i, db_f, db_o, db_g,
                     dW_out, db_out]
            t_step += 1
            for i, (p, gr) in enumerate(zip(all_params, grads)):
                if i < 12:  # lstm params have L2 on weight matrices only
                    if i in (0,1,2,3,4,5,6,7):  # W and U matrices
                        gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t_step)
                v_hat = v / (1 - 0.999 ** t_step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # embedding update (no L2)
            m, v = state[12] if len(state) > 12 else (np.zeros_like(emb), np.zeros_like(emb))
            # we didn't include emb in all_params; handle separately
            # Actually we should include emb in params. Let's fix: add emb to all_params and state.
            # But to keep code simple, we'll update emb here with its own Adam state.
            # We'll create emb state before loop.
            pass
        # end batch
    # end epoch

    # The above loop misses emb update. Let's restructure: include emb in all_params.
    # Rewriting training loop with emb included.

    # Re-init with emb in params
    all_params = [emb] + lstm_params + out_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in all_params]
    t_step = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]
            yb = y[idx]
            B = len(idx)
            x_emb = emb[xb].transpose(1, 0, 2)
            h0 = np.zeros((B, H), np.float32)
            c0 = np.zeros((B, H), np.float32)
            h, c, gates = lstm_forward(x_emb, h0, c0, lstm_params)
            logits = h[-1] @ W_out + b_out
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)
            dW_out = h[-1].T @ dlogits + L2 * W_out
            db_out = dlogits.sum(0)
            dh_next = np.zeros((16, B, H), np.float32)
            dh_next[-1] = dlogits @ W_out.T
            dc_next = np.zeros((16, B, H), np.float32)
            (dW_i, dW_f, dW_o, dW_g,
             dU_i, dU_f, dU_o, dU_g,
             db_i, db_f, db_o, db_g), dx_emb, _, _ = lstm_backward(
                dh_next, dc_next, x_emb, h, c, gates, lstm_params)
            demb = np.zeros_like(emb)
            for t in range(16):
                np.add.at(demb, xb[:, t], dx_emb[t])
            grads = [demb, dW_i, dW_f, dW_o, dW_g,
                     dU_i, dU_f, dU_o, dU_g,
                     db_i, db_f, db_o, db_g,
                     dW_out, db_out]
            t_step += 1
            for i, (p, gr) in enumerate(zip(all_params, grads)):
                if i == 0:
                    pass  # no L2 on emb
                elif i in (1,2,3,4,5,6,7,8):  # W and U matrices
                    gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t_step)
                v_hat = v / (1 - 0.999 ** t_step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x4C53544D  # "LSTM"
    header = struct.pack("<5i", magic, 16, E, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W_i.astype("<f4").tobytes()
    out += W_f.astype("<f4").tobytes()
    out += W_o.astype("<f4").tobytes()
    out += W_g.astype("<f4").tobytes()
    out += U_i.astype("<f4").tobytes()
    out += U_f.astype("<f4").tobytes()
    out += U_o.astype("<f4").tobytes()
    out += U_g.astype("<f4").tobytes()
    out += b_i.astype("<f4").tobytes()
    out += b_f.astype("<f4").tobytes()
    out += b_o.astype("<f4").tobytes()
    out += b_g.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* LSTM next-char inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4C53544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 16 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L * (256L * E
        + 4L * E * H + 4L * H * H + 4L * H
        + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_i = p; p += E * H;
    const float *W_f = p; p += E * H;
    const float *W_o = p; p += E * H;
    const float *W_g = p; p += E * H;
    const float *U_i = p; p += H * H;
    const float *U_f = p; p += H * H;
    const float *U_o = p; p += H * H;
    const float *U_g = p; p += H * H;
    const float *b_i = p; p += H;
    const float *b_f = p; p += H;
    const float *b_o = p; p += H;
    const float *b_g = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float h[H], c[H];
    float x_emb[E];
    float gates[4][H];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(h));
        memset(c, 0, sizeof(c));
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(x_emb, e, sizeof(x_emb));
            // input gate
            for (int u = 0; u < H; u++) {
                float sum = b_i[u];
                for (int v = 0; v < E; v++) sum += x_emb[v] * W_i[v * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_i[v * H + u];
                gates[0][u] = sigmoidf(sum);
            }
            // forget gate
            for (int u = 0; u < H; u++) {
                float sum = b_f[u];
                for (int v = 0; v < E; v++) sum += x_emb[v] * W_f[v * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_f[v * H + u];
                gates[1][u] = sigmoidf(sum);
            }
            // output gate
            for (int u = 0; u < H; u++) {
                float sum = b_o[u];
                for (int v = 0; v < E; v++) sum += x_emb[v] * W_o[v * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_o[v * H + u];
                gates[2][u] = sigmoidf(sum);
            }
            // cell candidate
            for (int u = 0; u < H; u++) {
                float sum = b_g[u];
                for (int v = 0; v < E; v++) sum += x_emb[v] * W_g[v * H + u];
                for (int v = 0; v < H; v++) sum += h[v] * U_g[v * H + u];
                gates[3][u] = tanhf(sum);
            }
            // cell state
            for (int u = 0; u < H; u++) {
                c[u] = gates[1][u] * c[u] + gates[0][u] * gates[3][u];
            }
            // hidden state
            for (int u = 0; u < H; u++) {
                h[u] = gates[2][u] * tanhf(c[u]);
            }
        }
        // output layer
        for (int cl = 0; cl < C; cl++) {
            float sum = b_out[cl];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[u * C + cl];
            logits[cl] = sum;
        }
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```