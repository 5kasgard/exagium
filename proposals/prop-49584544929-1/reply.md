```hypothesis
A GRU with learned byte embeddings (label-gru) processes the 16-byte context sequentially, capturing variable-range dependencies and generalizing better than fixed-order n-grams. With 24k training items, a small GRU (embedding 32, hidden 128) can learn sequential patterns that elude linear/MLP models. If dev accuracy does not exceed 0.5157, the task likely demands explicit high-order n-gram counting that neural models cannot sample-efficiently learn.
```
```python
"""label-gru: GRU with byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

EMB_DIM = 32
HIDDEN_DIM = 128
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80
CLIP = 1.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_grad(y):
    return y * (1.0 - y)


def tanh_grad(y):
    return 1.0 - y * y


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    V = 256

    rng = np.random.default_rng(SEED)

    # Xavier init for embeddings
    scale_emb = math.sqrt(3.0 / EMB_DIM)
    Emb = rng.uniform(-scale_emb, scale_emb, (V, EMB_DIM)).astype(np.float32)

    # GRU weights: [W_r, U_r, b_r, W_z, U_z, b_z, W_h, U_h, b_h]
    # each W: (EMB_DIM, HIDDEN_DIM), U: (HIDDEN_DIM, HIDDEN_DIM), b: (HIDDEN_DIM,)
    def xavier(fan_in, fan_out):
        return math.sqrt(6.0 / (fan_in + fan_out))

    scale_w = xavier(EMB_DIM, HIDDEN_DIM)
    scale_u = xavier(HIDDEN_DIM, HIDDEN_DIM)
    W_r = rng.uniform(-scale_w, scale_w, (EMB_DIM, HIDDEN_DIM)).astype(np.float32)
    U_r = rng.uniform(-scale_u, scale_u, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_r = np.zeros(HIDDEN_DIM, np.float32)
    W_z = rng.uniform(-scale_w, scale_w, (EMB_DIM, HIDDEN_DIM)).astype(np.float32)
    U_z = rng.uniform(-scale_u, scale_u, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_z = np.zeros(HIDDEN_DIM, np.float32)
    W_h = rng.uniform(-scale_w, scale_w, (EMB_DIM, HIDDEN_DIM)).astype(np.float32)
    U_h = rng.uniform(-scale_u, scale_u, (HIDDEN_DIM, HIDDEN_DIM)).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, np.float32)

    # Output layer
    scale_out = xavier(HIDDEN_DIM, C)
    W_out = rng.uniform(-scale_out, scale_out, (HIDDEN_DIM, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [Emb, W_r, U_r, b_r, W_z, U_z, b_z, W_h, U_h, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass: store intermediates for BPTT
            # x_embed: (B, 16, EMB_DIM)
            x_embed = Emb[xb]
            h = np.zeros((B, HIDDEN_DIM), np.float32)
            # storage per step
            r_gate = np.zeros((B, 16, HIDDEN_DIM), np.float32)
            z_gate = np.zeros((B, 16, HIDDEN_DIM), np.float32)
            h_tilde = np.zeros((B, 16, HIDDEN_DIM), np.float32)
            h_seq = np.zeros((B, 16, HIDDEN_DIM), np.float32)

            for step in range(d):
                x = x_embed[:, step, :]          # (B, EMB_DIM)
                # reset gate
                r = sigmoid(x @ W_r + h @ U_r + b_r)
                # update gate
                z = sigmoid(x @ W_z + h @ U_z + b_z)
                # candidate
                h_cand = np.tanh(x @ W_h + (r * h) @ U_h + b_h)
                # new hidden
                h = (1.0 - z) * h + z * h_cand

                r_gate[:, step, :] = r
                z_gate[:, step, :] = z
                h_tilde[:, step, :] = h_cand
                h_seq[:, step, :] = h

            # Output logits from final hidden state
            logits = h @ W_out + b_out            # (B, C)
            # Softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # Backward pass
            # dlogits: (B, C)
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Output layer grads
            dW_out = h.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)

            # dh from output
            dh = dlogits @ W_out.T                 # (B, HIDDEN_DIM)

            # Initialize param grads
            dEmb = np.zeros_like(Emb)
            dW_r = np.zeros_like(W_r); dU_r = np.zeros_like(U_r); db_r = np.zeros_like(b_r)
            dW_z = np.zeros_like(W_z); dU_z = np.zeros_like(U_z); db_z = np.zeros_like(b_z)
            dW_h = np.zeros_like(W_h); dU_h = np.zeros_like(U_h); db_h = np.zeros_like(b_h)

            # BPTT through time (16 steps)
            for step in reversed(range(d)):
                h_prev = h_seq[:, step - 1, :] if step > 0 else np.zeros((B, HIDDEN_DIM), np.float32)
                r = r_gate[:, step, :]
                z = z_gate[:, step, :]
                h_cand = h_tilde[:, step, :]
                x = x_embed[:, step, :]

                # dh splits to (1-z) path and z * h_cand path
                dh_cand = dh * z
                dh_z = dh * (h_cand - h_prev)
                dh_prev = dh * (1.0 - z)

                # Candidate tanh
                dtanh = dh_cand * tanh_grad(h_cand)          # (B, H)
                dW_h += x.T @ dtanh
                dU_h += (r * h_prev).T @ dtanh
                db_h += dtanh.sum(axis=0)

                # Update gate sigmoid
                dz = dh_z * sigmoid_grad(z)
                dW_z += x.T @ dz
                dU_z += h_prev.T @ dz
                db_z += dz.sum(axis=0)

                # Reset gate sigmoid
                dr = (dtanh @ U_h.T) * (h_prev * sigmoid_grad(r))
                dW_r += x.T @ dr
                dU_r += h_prev.T @ dr
                db_r += dr.sum(axis=0)

                # dx from all three gates
                dx = (dr @ W_r.T) + (dz @ W_z.T) + (dtanh @ W_h.T)
                dEmb[xb[:, step]] += dx

                # dh_prev accumulates from (1-z) path and from r*h_prev in candidate
                dh_prev += (dr @ U_r.T) + (dz @ U_z.T) + ((dtanh @ U_h.T) * r)
                dh = dh_prev

            # L2 on recurrent weights (already added to output layer)
            dW_r += L2 * W_r; dU_r += L2 * U_r
            dW_z += L2 * W_z; dU_z += L2 * U_z
            dW_h += L2 * W_h; dU_h += L2 * U_h

            grads = [dEmb, dW_r, dU_r, db_r, dW_z, dU_z, db_z, dW_h, dU_h, db_h, dW_out, db_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Magic: 0x47525531 ('GRU1'), then d, EMB_DIM, HIDDEN_DIM, C
    # Order: Emb, W_r, U_r, b_r, W_z, U_z, b_z, W_h, U_h, b_h, W_out, b_out
    out = struct.pack("<5i", 0x47525531, d, EMB_DIM, HIDDEN_DIM, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: one-byte class index per record. */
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    float *p = (float *)(hd + 5);
    float *Emb = p; p += 256 * E;
    float *W_r = p; p += E * H; float *U_r = p; p += H * H; float *b_r = p; p += H;
    float *W_z = p; p += E * H; float *U_z = p; p += H * H; float *b_z = p; p += H;
    float *W_h = p; p += E * H; float *U_h = p; p += H * H; float *b_h = p; p += H;
    float *W_out = p; p += H * C; float *b_out = p; p += C;

    size_t expected = 20 + 4 * (256 * E + 3 * (E * H + H * H + H) + H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *h_cand = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_embed = malloc(E * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            /* embedding lookup */
            const float *e = Emb + xi[step] * E;
            memcpy(x_embed, e, E * sizeof(float));

            /* r = sigmoid(x W_r + h U_r + b_r) */
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k = 0; k < E; k++) sum += x_embed[k] * W_r[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * U_r[k * H + j];
                r[j] = sigmoid(sum);
            }
            /* z = sigmoid(x W_z + h U_z + b_z) */
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k = 0; k < E; k++) sum += x_embed[k] * W_z[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * U_z[k * H + j];
                z[j] = sigmoid(sum);
            }
            /* h_cand = tanh(x W_h + (r * h) U_h + b_h) */
            for (int j = 0; j < H; j++) tmp[j] = r[j] * h[j];
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += x_embed[k] * W_h[k * H + j];
                for (int k = 0; k < H; k++) sum += tmp[k] * U_h[k * H + j];
                h_cand[j] = tanh_f(sum);
            }
            /* h = (1 - z) * h + z * h_cand */
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_cand[j];
        }
        /* output logits */
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j * C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```