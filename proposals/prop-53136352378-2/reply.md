```hypothesis
We propose a GRU-based character-level language model with a 32-dim embedding and a 64-unit GRU layer. The model processes the 16-byte context sequentially, capturing temporal dependencies better than bag-of-words or n-gram models. With careful Xavier initialization, Adam optimization (lr=1e-3, L2=1e-4), and 50 epochs, it should surpass the Kneser-Ney baseline (0.5157) on dev accuracy while keeping inference cost low (~10k instructions/item). If dev accuracy remains below 0.50, the hypothesis fails.
```

```python
"""GRU family for next-character prediction from 16-byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Exports weights as: magic=0x47525531, d, D, H, C; then float32 arrays in order:
embed[256*D], W_z_x[D*H], W_z_h[H*H], b_z[H], W_r_x[D*H], W_r_h[H*H], b_r[H],
W_h_x[D*H], W_h_h[H*H], b_h[H], W_out[H*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x D
    embed = (rng.uniform(-1, 1, (256, D)) * math.sqrt(3.0 / D)).astype(np.float32)
    # GRU gates: z, r, h
    def xavier_fan_in(fan_in, fan_out):
        return rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))
    W_z_x = xavier_fan_in(D, H).astype(np.float32)
    W_z_h = xavier_fan_in(H, H).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    W_r_x = xavier_fan_in(D, H).astype(np.float32)
    W_r_h = xavier_fan_in(H, H).astype(np.float32)
    b_r = np.zeros(H, np.float32)
    W_h_x = xavier_fan_in(D, H).astype(np.float32)
    W_h_h = xavier_fan_in(H, H).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # Output layer
    W_out = xavier_fan_in(H, C).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [embed, W_z_x, W_z_h, b_z, W_r_x, W_r_h, b_r, W_h_x, W_h_h, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-allocate buffers for forward pass (max batch size)
    # We'll allocate inside the batch loop to match batch size.

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, 16) uint8
            yb = y[idx]          # (B,) int64
            B = Xb.shape[0]

            # Forward pass
            # Cache for backward
            h_seq = np.zeros((17, B, H), np.float32)   # h_seq[0] = 0
            z_seq = np.zeros((16, B, H), np.float32)
            r_seq = np.zeros((16, B, H), np.float32)
            hc_seq = np.zeros((16, B, H), np.float32)
            x_emb_seq = np.zeros((16, B, D), np.float32)

            for step in range(16):
                bytes_step = Xb[:, step]          # (B,)
                x_emb = embed[bytes_step]         # (B, D)
                x_emb_seq[step] = x_emb
                h_prev = h_seq[step]

                # Update gate
                z = sigmoid(x_emb @ W_z_x + h_prev @ W_z_h + b_z)
                # Reset gate
                r = sigmoid(x_emb @ W_r_x + h_prev @ W_r_h + b_r)
                # Candidate
                h_cand = tanh(x_emb @ W_h_x + (r * h_prev) @ W_h_h + b_h)
                # New hidden
                h_new = (1 - z) * h_prev + z * h_cand

                z_seq[step] = z
                r_seq[step] = r
                hc_seq[step] = h_cand
                h_seq[step + 1] = h_new

            h_final = h_seq[16]                  # (B, H)
            logits = h_final @ W_out + b_out     # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                  # (B, C)

            # Gradients for output layer
            dW_out = h_final.T @ dlogits         # (H, C)
            db_out = dlogits.sum(axis=0)         # (C,)

            # Backprop through time
            dh_next = dlogits @ W_out.T          # (B, H)

            # Initialize parameter gradients
            grads = [np.zeros_like(p) for p in params]
            dEmbed = grads[0]
            dW_z_x, dW_z_h, db_z = grads[1], grads[2], grads[3]
            dW_r_x, dW_r_h, db_r = grads[4], grads[5], grads[6]
            dW_h_x, dW_h_h, db_h = grads[7], grads[8], grads[9]
            grads[10] = dW_out
            grads[11] = db_out

            for step in reversed(range(16)):
                h_prev = h_seq[step]
                z = z_seq[step]
                r = r_seq[step]
                h_cand = hc_seq[step]
                x_emb = x_emb_seq[step]
                bytes_step = Xb[:, step]

                # Gradient wrt h_new
                dh_prev = dh_next * (1 - z)
                dz = dh_next * (h_cand - h_prev)
                dh_cand = dh_next * z

                # Backprop through h_cand = tanh(...)
                dtanh = dh_cand * (1 - h_cand * h_cand)   # (B, H)

                # Gradients for candidate gate
                dW_h_x += x_emb.T @ dtanh
                dW_h_h += (r * h_prev).T @ dtanh
                db_h += dtanh.sum(axis=0)
                dx_emb = dtanh @ W_h_x.T
                d_rh = dtanh @ W_h_h.T      # gradient wrt (r * h_prev)

                # Backprop through r * h_prev
                dr = d_rh * h_prev
                dh_prev += d_rh * r

                # Backprop through reset gate r = sigmoid(...)
                dr_sig = dr * r * (1 - r)
                dW_r_x += x_emb.T @ dr_sig
                dW_r_h += h_prev.T @ dr_sig
                db_r += dr_sig.sum(axis=0)
                dx_emb += dr_sig @ W_r_x.T
                dh_prev += dr_sig @ W_r_h.T

                # Backprop through update gate z = sigmoid(...)
                dz_sig = dz * z * (1 - z)
                dW_z_x += x_emb.T @ dz_sig
                dW_z_h += h_prev.T @ dz_sig
                db_z += dz_sig.sum(axis=0)
                dx_emb += dz_sig @ W_z_x.T
                dh_prev += dz_sig @ W_z_h.T

                # Accumulate embedding gradients (use np.add.at for repeated indices)
                np.add.at(dEmbed, bytes_step, dx_emb)

                dh_next = dh_prev

            # Add L2 regularization gradients (only for weight matrices, not biases)
            weight_indices = [0, 1, 2, 4, 5, 7, 8, 10]  # embed, W_z_x, W_z_h, W_r_x, W_r_h, W_h_x, W_h_h, W_out
            for i in weight_indices:
                grads[i] += L2 * params[i]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x47525531  # 'GRU1'
    header = struct.pack("<5i", magic, d, D, H, C)
    blob = header
    for p in params:
        blob += p.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* GRU inference for next-character prediction: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected file size: header(20) + floats * 4 bytes
    long expected_floats = (long)256 * D
                         + (long)D * H * 3   // W_z_x, W_r_x, W_h_x
                         + (long)H * H * 3   // W_z_h, W_r_h, W_h_h
                         + (long)H * 3       // b_z, b_r, b_h
                         + (long)H * C       // W_out
                         + (long)C;          // b_out
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * D;
    const float *W_z_x = p; p += D * H;
    const float *W_z_h = p; p += H * H;
    const float *b_z = p; p += H;
    const float *W_r_x = p; p += D * H;
    const float *W_r_h = p; p += H * H;
    const float *b_r = p; p += H;
    const float *W_h_x = p; p += D * H;
    const float *W_h_h = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_cand = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc((D > H ? D : H) * sizeof(float)); // temporary for matvec

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            const float *x_emb = embed + xi[step] * D;

            // z = sigmoid(x_emb * W_z_x + h * W_z_h + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int ii = 0; ii < D; ii++) sum += x_emb[ii] * W_z_x[ii * H + j];
                for (int ii = 0; ii < H; ii++) sum += h[ii] * W_z_h[ii * H + j];
                z[j] = sigmoidf(sum);
            }

            // r = sigmoid(x_emb * W_r_x + h * W_r_h + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int ii = 0; ii < D; ii++) sum += x_emb[ii] * W_r_x[ii * H + j];
                for (int ii = 0; ii < H; ii++) sum += h[ii] * W_r_h[ii * H + j];
                r[j] = sigmoidf(sum);
            }

            // h_cand = tanh(x_emb * W_h_x + (r * h) * W_h_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int ii = 0; ii < D; ii++) sum += x_emb[ii] * W_h_x[ii * H + j];
                for (int ii = 0; ii < H; ii++) sum += (r[ii] * h[ii]) * W_h_h[ii * H + j];
                h_cand[j] = tanhf(sum);
            }

            // h = (1 - z) * h + z * h_cand
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_cand[j];
            }
        }

        // logits = h * W_out + b_out
        for (int j = 0; j < C; j++) {
            float sum = b_out[j];
            for (int ii = 0; ii < H; ii++) sum += h[ii] * W_out[ii * C + j];
            logits[j] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }

    free(h); free(z); free(r); free(h_cand); free(logits); free(tmp);
    return 0;
}
```