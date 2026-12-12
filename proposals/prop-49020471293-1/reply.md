```hypothesis
Family: label-lstm (single-layer LSTM with shared byte embeddings).
Why: Character-level language modeling benefits from sequential state; shared embeddings generalize across positions unlike per-position tables; LSTM gating handles 16-step dependencies better than n-gram backoff.
Failure: Dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear (~15k Ir/item).
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
D = 32          # embedding dim
H = 64          # hidden size
MAGIC = 0x4C53544D  # 'LSTM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    V = card["classes"]          # 65
    class_chars = card["class_chars"]
    # byte -> class index mapping
    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # load data
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_raw.shape[0]
    # map raw bytes to class indices
    X = byte_to_idx[X_raw]  # (N, 16) uint8

    # split tuning (last 20%) - not used for hyperparams, but kept for protocol
    tune_start = int(0.8 * N)

    rng = np.random.default_rng(SEED)

    # init parameters
    E = rng.normal(0, 0.1, (V, D)).astype(np.float32)
    W_x = rng.uniform(-np.sqrt(6/D), np.sqrt(6/D), (D, 4*H)).astype(np.float32)
    W_h = rng.uniform(-np.sqrt(6/H), np.sqrt(6/H), (H, 4*H)).astype(np.float32)
    b = np.zeros(4*H, np.float32)
    b[H:2*H] = 1.0  # forget gate bias
    W_out = rng.uniform(-np.sqrt(6/H), np.sqrt(6/H), (H, V)).astype(np.float32)
    b_out = np.zeros(V, np.float32)

    params = [E, W_x, W_h, b, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_idx = X[idx]      # (B, 16)
            y_idx = y[idx]      # (B,)
            B = len(idx)

            # forward
            emb = E[x_idx]      # (B, 16, D)
            h = np.zeros((B, H), np.float32)
            c = np.zeros((B, H), np.float32)
            hs = np.zeros((B, 16, H), np.float32)
            cs = np.zeros((B, 16, H), np.float32)
            gates = np.zeros((B, 16, 4*H), np.float32)
            i_gate = np.zeros((B, 16, H), np.float32)
            f_gate = np.zeros((B, 16, H), np.float32)
            g_gate = np.zeros((B, 16, H), np.float32)
            o_gate = np.zeros((B, 16, H), np.float32)

            for step in range(16):
                x_t = emb[:, step, :]
                gate_t = x_t @ W_x + h @ W_h + b
                gates[:, step, :] = gate_t
                i_t = sigmoid(gate_t[:, :H])
                f_t = sigmoid(gate_t[:, H:2*H])
                g_t = np.tanh(gate_t[:, 2*H:3*H])
                o_t = sigmoid(gate_t[:, 3*H:])
                i_gate[:, step, :] = i_t
                f_gate[:, step, :] = f_t
                g_gate[:, step, :] = g_t
                o_gate[:, step, :] = o_t
                c = f_t * c + i_t * g_t
                h = o_t * np.tanh(c)
                hs[:, step, :] = h
                cs[:, step, :] = c

            # output
            logits = h @ W_out + b_out
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), y_idx] + 1e-12).mean()

            # backward
            dlogits = probs
            dlogits[np.arange(B), y_idx] -= 1
            dlogits /= B

            dW_out = hs[:, -1, :].T @ dlogits
            db_out = dlogits.sum(axis=0)

            dh = dlogits @ W_out.T
            dc = np.zeros((B, H), np.float32)

            dE = np.zeros_like(E)
            dW_x = np.zeros_like(W_x)
            dW_h = np.zeros_like(W_h)
            db = np.zeros_like(b)

            for step in reversed(range(16)):
                h_t = hs[:, step, :]
                c_t = cs[:, step, :]
                c_prev = cs[:, step-1, :] if step > 0 else np.zeros((B, H), np.float32)
                i_t = i_gate[:, step, :]
                f_t = f_gate[:, step, :]
                g_t = g_gate[:, step, :]
                o_t = o_gate[:, step, :]

                tanh_c = np.tanh(c_t)
                dtanh_c = 1 - tanh_c**2

                dc += dh * o_t * dtanh_c

                di_t = dc * g_t
                dg_t = dc * i_t
                df_t = dc * c_prev
                dc_prev = dc * f_t

                di_gate = di_t * i_t * (1 - i_t)
                df_gate = df_t * f_t * (1 - f_t)
                dg_gate = dg_t * (1 - g_t**2)
                do_gate = (dh * tanh_c) * o_t * (1 - o_t)

                dgate = np.concatenate([di_gate, df_gate, dg_gate, do_gate], axis=1)

                x_t = emb[:, step, :]
                h_prev = hs[:, step-1, :] if step > 0 else np.zeros((B, H), np.float32)

                dW_x += x_t.T @ dgate
                dW_h += h_prev.T @ dgate
                db += dgate.sum(axis=0)

                # embedding gradient
                dE_t = dgate @ W_x.T
                np.add.at(dE, x_idx[:, step], dE_t)

                dh = dgate @ W_h.T
                dc = dc_prev

            grads = [dE, dW_x, dW_h, db, dW_out, db_out]
            # L2 regularization on weights (not biases)
            grads[0] += L2 * E
            grads[1] += L2 * W_x
            grads[2] += L2 * W_h
            grads[4] += L2 * W_out

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights.bin
    # format: magic, d, H, C, map[256], then flat float32 arrays
    out = struct.pack("<4i", MAGIC, D, H, V)
    out += byte_to_idx.tobytes()
    out += E.astype("<f4").tobytes()
    out += W_x.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 + 256) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x4C53544D) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (C != 65 || D != 32 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    unsigned char *byte_to_idx = wb + 16;
    float *pf = (float*)(wb + 16 + 256);
    size_t expect_floats = (size_t)C*D + (size_t)D*4*H + (size_t)H*4*H + 4*H + (size_t)H*C + C;
    if (nw != 16 + 256 + (long)expect_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *E = pf; pf += C*D;
    float *W_x = pf; pf += D*4*H;
    float *W_h = pf; pf += H*4*H;
    float *b = pf; pf += 4*H;
    float *W_out = pf; pf += H*C;
    float *b_out = pf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *c = calloc(H, sizeof(float));
    float *gates = malloc(4*H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(D * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H*sizeof(float));
        memset(c, 0, H*sizeof(float));

        for (int step = 0; step < 16; step++) {
            int idx = byte_to_idx[xi[step]];
            if (idx >= C) idx = 0;

            // x_emb = E[idx]
            memcpy(x_emb, E + (size_t)idx * D, D*sizeof(float));

            // gates = x_emb * W_x + h * W_h + b
            for (int g = 0; g < 4*H; g++) {
                float sum = b[g];
                for (int d = 0; d < D; d++) sum += x_emb[d] * W_x[(size_t)d*4*H + g];
                for (int u = 0; u < H; u++) sum += h[u] * W_h[(size_t)u*4*H + g];
                gates[g] = sum;
            }

            // LSTM step
            for (int u = 0; u < H; u++) {
                float i_g = sigmoidf(gates[u]);
                float f_g = sigmoidf(gates[H+u]);
                float g_g = tanhf(gates[2*H+u]);
                float o_g = sigmoidf(gates[3*H+u]);
                c[u] = f_g * c[u] + i_g * g_g;
                h[u] = o_g * tanhf(c[u]);
            }
        }

        // logits = h * W_out + b_out
        for (int v = 0; v < C; v++) {
            float sum = b_out[v];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[(size_t)u*C + v];
            logits[v] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int v = 1; v < C; v++) if (logits[v] > logits[best]) best = (unsigned char)v;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```