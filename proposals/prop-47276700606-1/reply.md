```hypothesis
Family: label-gru — a GRU character-level language model with shared byte embeddings.
Why: The 16-byte context is a sequence; a recurrent model captures variable-length dependencies better than per-position feedforward nets or n-grams. Shared embeddings generalize across positions and reduce parameters.
Failure sign: If dev accuracy ≤ 0.5157 (Kneser-Ney) or training diverges due to insufficient data for recurrent optimization.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 64          # embedding dimension
H = 128         # GRU hidden size
LR = 1e-3       # Adam learning rate
L2 = 1e-5       # L2 regularization
BATCH = 64      # minibatch size
MAX_EPOCHS = 50 # max epochs
SEED = 1        # fixed seed
CLIP = 1.0      # gradient clipping threshold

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
    d = card["input"]["bytes"]      # 16
    C = card["classes"]             # 65
    V = 256                         # byte vocabulary (0..255)

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = X_bytes.astype(np.int32)    # (N, d)
    y = y_bytes.astype(np.int64)    # (N,)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale = 0.01
    emb = rng.normal(0, scale, (V, E)).astype(np.float32)

    W_z = rng.normal(0, scale, (E, H)).astype(np.float32)
    U_z = rng.normal(0, scale, (H, H)).astype(np.float32)
    b_z = np.zeros(H, np.float32)

    W_r = rng.normal(0, scale, (E, H)).astype(np.float32)
    U_r = rng.normal(0, scale, (H, H)).astype(np.float32)
    b_r = np.zeros(H, np.float32)

    W_h = rng.normal(0, scale, (E, H)).astype(np.float32)
    U_h = rng.normal(0, scale, (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)

    W_out = rng.normal(0, scale, (H, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Forward pass
            x_emb = emb[x]      # (B, d, E)
            h = np.zeros((B, H), np.float32)

            # Store intermediates for backward
            z_list = []
            r_list = []
            h_tilde_list = []
            h_list = [h.copy()]

            for step in range(d):
                x_t = x_emb[:, step, :]          # (B, E)
                h_prev = h_list[-1]

                z = sigmoid(x_t @ W_z + h_prev @ U_z + b_z)
                r = sigmoid(x_t @ W_r + h_prev @ U_r + b_r)
                h_tilde = np.tanh(x_t @ W_h + (r * h_prev) @ U_h + b_h)
                h = (1 - z) * h_prev + z * h_tilde

                z_list.append(z)
                r_list.append(r)
                h_tilde_list.append(h_tilde)
                h_list.append(h.copy())

            # Output layer
            logits = h @ W_out + b_out            # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yy] + 1e-12).mean()

            # Backward pass
            dlogits = probs.copy()
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            dW_out = h.T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ W_out.T                # (B, H)

            # GRU gradients
            dW_z = np.zeros_like(W_z); dU_z = np.zeros_like(U_z); db_z = np.zeros_like(b_z)
            dW_r = np.zeros_like(W_r); dU_r = np.zeros_like(U_r); db_r = np.zeros_like(b_r)
            dW_h = np.zeros_like(W_h); dU_h = np.zeros_like(U_h); db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            dh_next = np.zeros((B, H), np.float32)
            for step in reversed(range(d)):
                h_prev = h_list[step]
                h_cur = h_list[step + 1]
                z = z_list[step]
                r = r_list[step]
                h_tilde = h_tilde_list[step]
                x_t = x_emb[:, step, :]

                dh_cur = dh + dh_next

                # h = (1-z)*h_prev + z*h_tilde
                dz = (h_tilde - h_prev) * dh_cur
                dh_tilde = z * dh_cur
                dh_prev = (1 - z) * dh_cur

                # z = sigmoid(az)
                daz = dz * z * (1 - z)
                dW_z += x_t.T @ daz
                dU_z += h_prev.T @ daz
                db_z += daz.sum(axis=0)

                # h_tilde = tanh(ah), ah = x_t@W_h + (r*h_prev)@U_h + b_h
                dah = dh_tilde * (1 - h_tilde**2)
                dW_h += x_t.T @ dah
                db_h += dah.sum(axis=0)
                dU_h += (r * h_prev).T @ dah

                # r * h_prev product
                d_rh = dah @ U_h.T                # (B, H)
                dr = d_rh * h_prev
                dh_prev += d_rh * r

                # r = sigmoid(ar)
                dar = dr * r * (1 - r)
                dW_r += x_t.T @ dar
                dU_r += h_prev.T @ dar
                db_r += dar.sum(axis=0)

                # Gradient to x_t
                dx_t = daz @ W_z.T + dar @ W_r.T + dah @ W_h.T
                for i in range(B):
                    demb[x[i, step]] += dx_t[i]

                # Propagate to h_prev
                dh_prev += daz @ U_z.T + dar @ U_r.T
                dh_next = dh_prev

            # L2 regularization
            grads = [demb, dW_z, dU_z, db_z, dW_r, dU_r, db_r, dW_h, dU_h, db_h, dW_out, db_out]
            for p, g in zip(params, grads):
                g += L2 * p

            # Gradient clipping
            total_norm = 0.0
            for g in grads:
                total_norm += np.sum(g * g)
            total_norm = math.sqrt(total_norm)
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x47525531  # 'GRU1'
    expected_size = (6 * 4 +
                     4 * (V * E + E * H + H * H + H +
                          E * H + H * H + H +
                          E * H + H * H + H +
                          H * C + C))
    out = struct.pack("<6i", magic, d, V, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_z.astype("<f4").tobytes()
    out += U_z.astype("<f4").tobytes()
    out += b_z.astype("<f4").tobytes()
    out += W_r.astype("<f4").tobytes()
    out += U_r.astype("<f4").tobytes()
    out += b_r.astype("<f4").tobytes()
    out += W_h.astype("<f4").tobytes()
    out += U_h.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    if len(out) != expected_size:
        sys.stderr.write(f"weight size mismatch: {len(out)} vs {expected_size}\n")
        sys.exit(1)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* GRU family for next-byte prediction: ./infer weights.bin in.rec N */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 256 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24L + 4L * ((long)V * E + 3L * E * H + 3L * H * H + 4L * H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_z = emb + (long)V * E;
    const float *U_z = W_z + (long)E * H;
    const float *b_z = U_z + (long)H * H;
    const float *W_r = b_z + H;
    const float *U_r = W_r + (long)E * H;
    const float *b_r = U_r + (long)H * H;
    const float *W_h =