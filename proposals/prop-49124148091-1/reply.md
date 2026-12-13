```hypothesis
We propose label-gru: a character-level GRU with learned byte embeddings. The GRU's recurrent structure naturally captures sequential dependencies in the 16-byte context, outperforming fixed-window models (linear, MLP) and n-grams on next-character prediction. With a small embedding size (32) and hidden size (64), it should exceed the 0.5157 accuracy of interpolated Kneser-Ney while keeping inference cost low (single-pass recurrent computation). If dev accuracy ≤ 0.5157 or inference instructions/item exceed label-kn's, the hypothesis fails.
```

```python
"""label-gru: GRU with byte embeddings for next-character prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x47525531, int32 d,E,H,C; float32 arrays in order:
emb[256*E], Wz[H*E], Uz[H*H], bz[H], Wr[H*E], Ur[H*H], br[H], Wh[H*E], Uh[H*H], bh[H], Wout[C*H], bout[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32        # embedding size
H = 64        # GRU hidden size
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30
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

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    # GRU weights
    Wz = rng.normal(0, np.sqrt(2.0/(E+H)), (H, E)).astype(np.float32)
    Uz = rng.normal(0, np.sqrt(2.0/(H+H)), (H, H)).astype(np.float32)
    bz = np.zeros(H, np.float32)
    Wr = rng.normal(0, np.sqrt(2.0/(E+H)), (H, E)).astype(np.float32)
    Ur = rng.normal(0, np.sqrt(2.0/(H+H)), (H, H)).astype(np.float32)
    br = np.zeros(H, np.float32)
    Wh = rng.normal(0, np.sqrt(2.0/(E+H)), (H, E)).astype(np.float32)
    Uh = rng.normal(0, np.sqrt(2.0/(H+H)), (H, H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Wout = rng.normal(0, np.sqrt(2.0/H), (C, H)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)
            # Store intermediates for backward
            hs = [h.copy()]
            zs, rs, hs_tilde = [], [], []
            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B, E)
                z = sigmoid(x_emb @ Wz.T + h @ Uz.T + bz)
                r = sigmoid(x_emb @ Wr.T + h @ Ur.T + br)
                h_tilde = np.tanh(x_emb @ Wh.T + (r * h) @ Uh.T + bh)
                h = (1 - z) * h + z * h_tilde
                hs.append(h.copy())
                zs.append(z); rs.append(r); hs_tilde.append(h_tilde)

            # Output
            logits = h @ Wout.T + bout            # (B, C)
            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                # (B, C)

            # Gradients for output layer
            grad_Wout = grad_logits.T @ h + L2 * Wout
            grad_bout = grad_logits.sum(axis=0)
            grad_h = grad_logits @ Wout            # (B, H)

            # Backprop through time
            grad_Wz = np.zeros_like(Wz); grad_Uz = np.zeros_like(Uz); grad_bz = np.zeros_like(bz)
            grad_Wr = np.zeros_like(Wr); grad_Ur = np.zeros_like(Ur); grad_br = np.zeros_like(br)
            grad_Wh = np.zeros_like(Wh); grad_Uh = np.zeros_like(Uh); grad_bh = np.zeros_like(bh)
            grad_emb = np.zeros_like(emb)

            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                z = zs[step]; r = rs[step]; h_tilde = hs_tilde[step]
                x_emb = emb[xb[:, step]]

                # dh = grad_h + gradient from next step (already accumulated in grad_h)
                # GRU equations:
                # h = (1-z)*h_prev + z*h_tilde
                # grad_h_tilde = grad_h * z
                # grad_z = grad_h * (h_tilde - h_prev)
                # grad_h_prev = grad_h * (1-z) + grad_z * Uz^T * z*(1-z) + grad_r * Ur^T * r*(1-r) + grad_h_tilde * Uh^T * (1-h_tilde^2) * r
                # But we compute gradients wrt parameters directly.

                # Gradient of h_tilde
                grad_h_tilde = grad_h * z
                # Gradient of z
                grad_z = grad_h * (h_tilde - h_prev) * z * (1 - z)
                # Gradient of r
                # h_tilde = tanh(Wh x + Uh (r*h_prev) + bh)
                # grad_r = (grad_h_tilde * (1 - h_tilde**2)) @ Uh * h_prev
                grad_r = (grad_h_tilde * (1 - h_tilde**2)) @ Uh * h_prev * r * (1 - r)
                # Gradient of h_prev (for next iteration)
                grad_h_prev = grad_h * (1 - z) + (grad_z @ Uz) + (grad_r @ Ur) + (grad_h_tilde * (1 - h_tilde**2) * r @ Uh)

                # Parameter gradients
                grad_Wz += grad_z.T @ x_emb
                grad_Uz += grad_z.T @ h_prev
                grad_bz += grad_z.sum(axis=0)

                grad_Wr += grad_r.T @ x_emb
                grad_Ur += grad_r.T @ h_prev
                grad_br += grad_r.sum(axis=0)

                grad_Wh += (grad_h_tilde * (1 - h_tilde**2)).T @ x_emb
                grad_Uh += (grad_h_tilde * (1 - h_tilde**2) * r).T @ h_prev
                grad_bh += (grad_h_tilde * (1 - h_tilde**2)).sum(axis=0)

                # Embedding gradient
                grad_x_emb = grad_z @ Wz + grad_r @ Wr + (grad_h_tilde * (1 - h_tilde**2)) @ Wh
                for b in range(B):
                    grad_emb[xb[b, step]] += grad_x_emb[b]

                grad_h = grad_h_prev

            # Add L2 regularization gradients (already added for Wout)
            grad_Wz += L2 * Wz; grad_Uz += L2 * Uz
            grad_Wr += L2 * Wr; grad_Ur += L2 * Ur
            grad_Wh += L2 * Wh; grad_Uh += L2 * Uh

            # Adam update
            grads = [grad_emb, grad_Wz, grad_Uz, grad_bz, grad_Wr, grad_Ur, grad_br,
                     grad_Wh, grad_Uh, grad_bh, grad_Wout, grad_bout]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # header: magic, d, E, H, C
    header = struct.pack("<5i", 0x47525531, d, E, H, C)
    # flatten all arrays in order
    arrays = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x47525531, int32 d,E,H,C; float32 arrays in order:
 * emb[256*E], Wz[H*E], Uz[H*H], bz[H], Wr[H*E], Ur[H*H], br[H], Wh[H*E], Uh[H*H], bh[H], Wout[C*H], bout[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected number of floats
    long expected_floats = 256L*E + 3L*H*(E+H) + 3L*H + C*H + C;
    long expected_bytes = 20 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256*E;
    const float *Wz = p; p += H*E;
    const float *Uz = p; p += H*H;
    const float *bz = p; p += H;
    const float *Wr = p; p += H*E;
    const float *Ur = p; p += H*H;
    const float *br = p; p += H;
    const float *Wh = p; p += H*E;
    const float *Uh = p; p += H*H;
    const float *bh = p; p += H;
    const float *Wout = p; p += C*H;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate buffers
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Reset hidden state
        memset(h, 0, H * sizeof(float));

        for (int step = 0; step < d; step++) {
            // Embedding lookup
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            // GRU step
            // z = sigmoid(Wz * x_emb + Uz * h + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E; k2++) sum += Wz[j*E + k2] * x_emb[k2];
                for (int k2 = 0; k2 < H; k2++) sum += Uz[j*H + k2] * h[k2];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(Wr * x_emb + Ur * h + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E; k2++) sum += Wr[j*E + k2] * x_emb[k2];
                for (int k2 = 0; k2 < H; k2++) sum += Ur[j*H + k2] * h[k2];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(Wh * x_emb + Uh * (r * h) + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += Wh[j*E + k2] * x_emb[k2];
                for (int k2 = 0; k2 < H; k2++) sum += Uh[j*H + k2] * (r[k2] * h[k2]);
                h_tilde[j] = tanh_f(sum);
            }
            // h_new = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += Wout[c*H + j] * h[j];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_new); free(x_emb); free(z); free(r); free(h_tilde); free(logits);
    if (x) free(x);
    return 0;
}
```