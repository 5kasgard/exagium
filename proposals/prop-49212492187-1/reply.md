```hypothesis
Family: label-lstm (single-layer LSTM with embeddings). Character-level language modeling benefits from sequential processing of the 16-byte context; an LSTM captures long-range dependencies and nonlinear patterns that n-grams miss. With 64-dim embeddings and 128 hidden units it stays small enough for fast CPU inference. If dev accuracy does not exceed 0.5157 (label-kn), the model capacity or training regimen is insufficient.
```

```python
"""label-lstm: single-layer LSTM for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: embedding(65->64) -> LSTM(64->128) -> linear(128->65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  magic=0x4C53544D, d=16, emb_dim=64, hidden=128, classes=65
  emb[65*64], W_ii[64*128], W_if[64*128], W_ig[64*128], W_io[64*128],
  W_hi[128*128], W_hf[128*128], W_hg[128*128], W_ho[128*128],
  b_i[128], b_f[128], b_g[128], b_o[128], W_out[128*65], b_out[65]
All float32.
"""
import json, math, struct, sys

import numpy as np

EMB_DIM = 64
HIDDEN = 128
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4C53544D  # 'LSTM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lstm_step(x, h, c, W_ii, W_if, W_ig, W_io, W_hi, W_hf, W_hg, W_ho, b_i, b_f, b_g, b_o):
    # x: (batch, emb_dim), h,c: (batch, hidden)
    i_gate = 1.0 / (1.0 + np.exp(-(x @ W_ii + h @ W_hi + b_i)))
    f_gate = 1.0 / (1.0 + np.exp(-(x @ W_if + h @ W_hf + b_f)))
    g_gate = np.tanh(x @ W_ig + h @ W_hg + b_g)
    o_gate = 1.0 / (1.0 + np.exp(-(x @ W_io + h @ W_ho + b_o)))
    c_new = f_gate * c + i_gate * g_gate
    h_new = o_gate * np.tanh(c_new)
    return h_new, c_new


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 16 and card["classes"] == 65
    rng = np.random.default_rng(SEED)

    # init
    emb = (rng.uniform(-1, 1, (65, EMB_DIM)) * math.sqrt(6.0 / 65)).astype(np.float32)
    def init_w(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    def init_b(size):
        return np.zeros(size, np.float32)

    W_ii, W_if, W_ig, W_io = [init_w(EMB_DIM, HIDDEN) for _ in range(4)]
    W_hi, W_hf, W_hg, W_ho = [init_w(HIDDEN, HIDDEN) for _ in range(4)]
    b_i, b_f, b_g, b_o = [init_b(HIDDEN) for _ in range(4)]
    W_out = init_w(HIDDEN, 65)
    b_out = init_b(65)

    params = [emb, W_ii, W_if, W_ig, W_io, W_hi, W_hf, W_hg, W_ho,
              b_i, b_f, b_g, b_o, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, 16)
            yb = y[idx]                # (B,)
            B = len(idx)

            # forward
            h = np.zeros((B, HIDDEN), np.float32)
            c = np.zeros((B, HIDDEN), np.float32)
            # store for backward
            xs = []
            hs = [h.copy()]
            cs = [c.copy()]
            gates = []
            for step in range(16):
                x_emb = emb[xb[:, step]]          # (B, EMB_DIM)
                xs.append(x_emb)
                i_gate = 1.0 / (1.0 + np.exp(-(x_emb @ W_ii + h @ W_hi + b_i)))
                f_gate = 1.0 / (1.0 + np.exp(-(x_emb @ W_if + h @ W_hf + b_f)))
                g_gate = np.tanh(x_emb @ W_ig + h @ W_hg + b_g)
                o_gate = 1.0 / (1.0 + np.exp(-(x_emb @ W_io + h @ W_ho + b_o)))
                gates.append((i_gate, f_gate, g_gate, o_gate))
                c = f_gate * c + i_gate * g_gate
                h = o_gate * np.tanh(c)
                hs.append(h.copy())
                cs.append(c.copy())

            logits = h @ W_out + b_out
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # backward
            grad_W_out = hs[-1].T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(0)
            dh = grad_logits @ W_out.T
            dc = np.zeros((B, HIDDEN), np.float32)

            grads = [np.zeros_like(p) for p in params]
            grads[-2] = grad_W_out
            grads[-1] = grad_b_out

            for step in reversed(range(16)):
                i_gate, f_gate, g_gate, o_gate = gates[step]
                h_prev = hs[step]
                c_prev = cs[step]
                x_emb = xs[step]

                # output gate
                do = dh * np.tanh(cs[step+1]) * o_gate * (1 - o_gate)
                # cell
                dc += dh * o_gate * (1 - np.tanh(cs[step+1])**2)
                df = dc * c_prev * f_gate * (1 - f_gate)
                di = dc * g_gate * i_gate * (1 - i_gate)
                dg = dc * i_gate * (1 - g_gate**2)
                dc = dc * f_gate

                # accumulate param grads
                grads[0][xb[:, step]] += (di @ W_ii.T + df @ W_if.T + dg @ W_ig.T + do @ W_io.T)
                grads[1] += x_emb.T @ di + L2 * W_ii
                grads[2] += x_emb.T @ df + L2 * W_if
                grads[3] += x_emb.T @ dg + L2 * W_ig
                grads[4] += x_emb.T @ do + L2 * W_io
                grads[5] += h_prev.T @ di + L2 * W_hi
                grads[6] += h_prev.T @ df + L2 * W_hf
                grads[7] += h_prev.T @ dg + L2 * W_hg
                grads[8] += h_prev.T @ do + L2 * W_ho
                grads[9] += di.sum(0)
                grads[10] += df.sum(0)
                grads[11] += dg.sum(0)
                grads[12] += do.sum(0)

                # propagate to previous step
                dh = (di @ W_hi.T + df @ W_hf.T + dg @ W_hg.T + do @ W_ho.T)

            # adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, EMB_DIM, HIDDEN, 65)
    out += emb.astype("<f4").tobytes()
    out += W_ii.astype("<f4").tobytes()
    out += W_if.astype("<f4").tobytes()
    out += W_ig.astype("<f4").tobytes()
    out += W_io.astype("<f4").tobytes()
    out += W_hi.astype("<f4").tobytes()
    out += W_hf.astype("<f4").tobytes()
    out += W_hg.astype("<f4").tobytes()
    out += W_ho.astype("<f4").tobytes()
    out += b_i.astype("<f4").tobytes()
    out += b_f.astype("<f4").tobytes()
    out += b_g.astype("<f4").tobytes()
    out += b_o.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lstm inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights layout (little-endian, float32):
 *   magic(0x4C53544D), d=16, emb_dim=64, hidden=128, classes=65
 *   emb[65*64], W_ii[64*128], W_if[64*128], W_ig[64*128], W_io[64*128],
 *   W_hi[128*128], W_hf[128*128], W_hg[128*128], W_ho[128*128],
 *   b_i[128], b_f[128], b_g[128], b_o[128], W_out[128*65], b_out[65]
 */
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wbytes = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wbytes;
    if (hdr[0] != 0x4C53544D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], emb_dim = hdr[2], hidden = hdr[3], classes = hdr[4];
    if (d != 16 || emb_dim != 64 || hidden != 128 || classes != 65) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    size_t expected = 20 +
        65 * 64 * 4 +
        4 * 64 * 128 * 4 +
        4 * 128 * 128 * 4 +
        4 * 128 * 4 +
        128 * 65 * 4 +
        65 * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *p = (float *)(wbytes + 20);
    float *emb = p; p += 65 * 64;
    float *W_ii = p; p += 64 * 128;
    float *W_if = p; p += 64 * 128;
    float *W_ig = p; p += 64 * 128;
    float *W_io = p; p += 64 * 128;
    float *W_hi = p; p += 128 * 128;
    float *W_hf = p; p += 128 * 128;
    float *W_hg = p; p += 128 * 128;
    float *W_ho = p; p += 128 * 128;
    float *b_i = p; p += 128;
    float *b_f = p; p += 128;
    float *b_g = p; p += 128;
    float *b_o = p; p += 128;
    float *W_out = p; p += 128 * 65;
    float *b_out = p;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden, sizeof(float));
    float *c = calloc(hidden, sizeof(float));
    float *x_emb = malloc(emb_dim * sizeof(float));
    float *gate = malloc(4 * hidden * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, hidden * sizeof(float));
        memset(c, 0, hidden * sizeof(float));

        for (int step = 0; step < 16; step++) {
            uint8_t byte = xi[step];
            float *e = emb + byte * emb_dim;
            memcpy(x_emb, e, emb_dim * sizeof(float));

            // input gate
            for (int j = 0; j < hidden; j++) {
                float sum = b_i[j];
                for (int k2 = 0; k2 < emb_dim; k2++) sum += x_emb[k2] * W_ii[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += h[k2] * W_hi[k2 * hidden + j];
                gate[j] = sigmoid(sum);
            }
            // forget gate
            for (int j = 0; j < hidden; j++) {
                float sum = b_f[j];
                for (int k2 = 0; k2 < emb_dim; k2++) sum += x_emb[k2] * W_if[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += h[k2] * W_hf[k2 * hidden + j];
                gate[hidden + j] = sigmoid(sum);
            }
            // cell gate
            for (int j = 0; j < hidden; j++) {
                float sum = b_g[j];
                for (int k2 = 0; k2 < emb_dim; k2++) sum += x_emb[k2] * W_ig[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += h[k2] * W_hg[k2 * hidden + j];
                gate[2 * hidden + j] = tanh_f(sum);
            }
            // output gate
            for (int j = 0; j < hidden; j++) {
                float sum = b_o[j];
                for (int k2 = 0; k2 < emb_dim; k2++) sum += x_emb[k2] * W_io[k2 * hidden + j];
                for (int k2 = 0; k2 < hidden; k2++) sum += h[k2] * W_ho[k2 * hidden + j];
                gate[3 * hidden + j] = sigmoid(sum);
            }

            // update cell and hidden
            for (int j = 0; j < hidden; j++) {
                float f = gate[hidden + j];
                float i_g = gate[j];
                float g = gate[2 * hidden + j];
                float o_g = gate[3 * hidden + j];
                c[j] = f * c[j] + i_g * g;
                h[j] = o_g * tanh_f(c[j]);
            }
        }

        // output layer
        for (int cl = 0; cl < classes; cl++) {
            float sum = b_out[cl];
            for (int j = 0; j < hidden; j++) sum += h[j] * W_out[j * classes + cl];
            logits[cl] = sum;
        }

        // argmax
        unsigned char best = 0;
        float best_val = logits[0];
        for (int cl = 1; cl < classes; cl++) {
            if (logits[cl] > best_val) { best_val = logits[cl]; best = (unsigned char)cl; }
        }
        put_rec(stdout, &best, 1);
    }

    free(h); free(c); free(x_emb); free(gate); free(logits);
    free(wbytes); if (x) free(x);
    return 0;
}
```