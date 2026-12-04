```hypothesis
Family: label-gru (GRU with embeddings). Character-level language modeling benefits from sequential processing; a small GRU can capture long-range dependencies in 16-byte context better than n-grams. If dev accuracy ≤ 0.51, the model is too weak or training insufficient.
```

```python
"""label-gru: GRU with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
E = 32          # embedding size
H = 64          # GRU hidden size
LR = 1e-3       # Adam learning rate
BATCH = 64
EPOCHS = 15
SEED = 1
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: 256 x E
    Emb = rng.uniform(-math.sqrt(3.0/E), math.sqrt(3.0/E), (256, E)).astype(np.float32)
    # GRU weights: separate for each gate
    def init_weight(fan_in, fan_out):
        return rng.uniform(-math.sqrt(6.0/(fan_in+fan_out)), math.sqrt(6.0/(fan_in+fan_out)), (fan_out, fan_in)).astype(np.float32)
    def init_bias(size):
        return np.zeros(size, np.float32)

    W_z_x = init_weight(E, H)
    W_z_h = init_weight(H, H)
    b_z = init_bias(H)

    W_r_x = init_weight(E, H)
    W_r_h = init_weight(H, H)
    b_r = init_bias(H)

    W_h_x = init_weight(E, H)
    W_h_h = init_weight(H, H)
    b_h = init_bias(H)

    W_out = init_weight(H, C)
    b_out = init_bias(C)

    # Adam state
    params = [Emb, W_z_x, W_z_h, b_z, W_r_x, W_r_h, b_r, W_h_x, W_h_h, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for s in range(0, n, BATCH):
            idx = indices[s:s+BATCH]
            if len(idx) < BATCH:
                continue
            X_batch = X[idx]
            y_batch = y[idx]
            bs = len(idx)

            # Forward pass
            h = np.zeros((bs, H), np.float32)
            h_seq = np.zeros((bs, d, H), np.float32)
            z_seq = np.zeros((bs, d, H), np.float32)
            r_seq = np.zeros((bs, d, H), np.float32)
            h_tilde_seq = np.zeros((bs, d, H), np.float32)
            x_emb_seq = np.zeros((bs, d, E), np.float32)

            for step in range(d):
                x_t = X_batch[:, step]
                x_emb = Emb[x_t]                 # (bs, E)
                x_emb_seq[:, step] = x_emb

                z_pre = x_emb @ W_z_x.T + h @ W_z_h.T + b_z
                r_pre = x_emb @ W_r_x.T + h @ W_r_h.T + b_r
                z = sigmoid(z_pre)
                r = sigmoid(r_pre)
                h_tilde_pre = x_emb @ W_h_x.T + (r * h) @ W_h_h.T + b_h
                h_tilde = np.tanh(h_tilde_pre)
                h = (1 - z) * h + z * h_tilde

                h_seq[:, step] = h
                z_seq[:, step] = z
                r_seq[:, step] = r
                h_tilde_seq[:, step] = h_tilde

            logits = h @ W_out.T + b_out
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(bs), y_batch] + 1e-12).mean()

            # Backward pass
            dlogits = probs.copy()
            dlogits[np.arange(bs), y_batch] -= 1
            dlogits /= bs

            # Output layer gradients
            dW_out = dlogits.T @ h
            db_out = np.sum(dlogits, axis=0)
            dh_next = dlogits @ W_out

            # Initialize parameter gradients
            dEmb = np.zeros_like(Emb)
            dW_z_x = np.zeros_like(W_z_x); dW_z_h = np.zeros_like(W_z_h); db_z = np.zeros_like(b_z)
            dW_r_x = np.zeros_like(W_r_x); dW_r_h = np.zeros_like(W_r_h); db_r = np.zeros_like(b_r)
            dW_h_x = np.zeros_like(W_h_x); dW_h_h = np.zeros_like(W_h_h); db_h = np.zeros_like(b_h)

            for step in reversed(range(d)):
                h_prev = h_seq[:, step-1] if step > 0 else np.zeros((bs, H), np.float32)
                x_emb = x_emb_seq[:, step]
                z = z_seq[:, step]
                r = r_seq[:, step]
                h_tilde = h_tilde_seq[:, step]
                h_cur = h_seq[:, step]

                dh = dh_next

                dh_tilde = dh * z
                dz = dh * (h_tilde - h_prev)
                dh_prev = dh * (1 - z)

                dh_gate = dh_tilde * (1 - h_tilde * h_tilde)
                dz_gate = dz * z * (1 - z)

                # Gradient through r*h_prev
                dr_h_prev = dh_gate @ W_h_h
                dr = dr_h_prev * h_prev
                dh_prev += dr_h_prev * r

                dr_gate = dr * r * (1 - r)

                # Accumulate weight gradients
                dW_z_x += dz_gate.T @ x_emb
                dW_z_h += dz_gate.T @ h_prev
                db_z += np.sum(dz_gate, axis=0)

                dW_r_x += dr_gate.T @ x_emb
                dW_r_h += dr_gate.T @ h_prev
                db_r += np.sum(dr_gate, axis=0)

                dW_h_x += dh_gate.T @ x_emb
                dW_h_h += dh_gate.T @ (r * h_prev)
                db_h += np.sum(dh_gate, axis=0)

                # Gradient to x_emb and h_prev from gates
                dx_emb = dz_gate @ W_z_x + dr_gate @ W_r_x + dh_gate @ W_h_x
                dh_prev += dz_gate @ W_z_h + dr_gate @ W_r_h + dh_gate @ W_h_h

                # Accumulate embedding gradients
                x_t = X_batch[:, step]
                np.add.at(dEmb, x_t, dx_emb)

                dh_next = dh_prev

            # Adam update
            grads = [dEmb, dW_z_x, dW_z_h, db_z, dW_r_x, dW_r_h, db_r, dW_h_x, dW_h_h, db_h, dW_out, db_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * gr * gr
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    magic = 0x47525531  # "GRU1"
    header = struct.pack("<5i", magic, E, H, C, d)
    out = header
    out += Emb.astype("<f4").tobytes()
    out += W_z_x.astype("<f4").tobytes()
    out += W_z_h.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += W_r_x.astype("<f4").tobytes()
    out += W_r_h.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += W_h_x.astype("<f4").tobytes()
    out += W_h_h.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (d != 16 || C < 1 || C > 256 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size in floats
    size_t exp_floats = 256*E + H*E + H*H + H + H*E + H*H + H + H*E + H*H + H + C*H + C;
    if (nw != 20 + (long)exp_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *Emb = p; p += 256*E;
    const float *W_z_x = p; p += H*E;
    const float *W_z_h = p; p += H*H;
    const float *b_z = p; p += H;
    const float *W_r_x = p; p += H*E;
    const float *W_r_h = p; p += H*H;
    const float *b_r = p; p += H;
    const float *W_h_x = p; p += H*E;
    const float *W_h_h = p; p += H*H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += C*H;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            for (int e = 0; e < E; e++) x_emb[e] = Emb[xi[step] * E + e];

            // z gate
            for (int u = 0; u < H; u++) {
                float sum = b_z[u];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_z_x[u * E + e];
                for (int v = 0; v < H; v++) sum += h[v] * W_z_h[u * H + v];
                z[u] = sigmoid(sum);
            }
            // r gate
            for (int u = 0; u < H; u++) {
                float sum = b_r[u];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_r_x[u * E + e];
                for (int v = 0; v < H; v++) sum += h[v] * W_r_h[u * H + v];
                r[u] = sigmoid(sum);
            }
            // h_tilde
            for (int u = 0; u < H; u++) {
                float sum = b_h[u];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_h_x[u * E + e];
                for (int v = 0; v < H; v++) sum += r[v] * h[v] * W_h_h[u * H + v];
                h_tilde[u] = tanhf(sum);
            }
            // new h
            for (int u = 0; u < H; u++) {
                h[u] = (1.0f - z[u]) * h[u] + z[u] * h_tilde[u];
            }
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int u = 0; u < H; u++) sum += h[u] * W_out[c * H + u];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```