```hypothesis
We propose label-gru: a GRU character-level language model with shared embeddings (E=32) and a 64-unit hidden state, trained with Adam. It should capture sequential dependencies better than fixed-order n-grams and generalize well on the small dataset due to parameter sharing across positions. If dev accuracy does not exceed 0.5157, it indicates the dataset is too small for neural sequence models to outperform a well-tuned Kneser-Ney baseline.
```
```python
"""label-gru: GRU character-level language model for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E = 32          # embedding size
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
CLIP = 5.0      # gradient clipping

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

def cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    probs = softmax(logits)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Deterministic RNG
    rng = np.random.default_rng(SEED)

    # Parameter initialization (Xavier/He)
    # Embedding: (C, E)
    emb = rng.normal(0, math.sqrt(1.0 / E), size=(C, E)).astype(np.float32)
    # GRU weights: input->gate (E, H), hidden->gate (H, H), biases (H,)
    # Gates: z (update), r (reset), h (candidate)
    Wz = rng.normal(0, math.sqrt(2.0 / (E + H)), size=(E, H)).astype(np.float32)
    Wr = rng.normal(0, math.sqrt(2.0 / (E + H)), size=(E, H)).astype(np.float32)
    Wh = rng.normal(0, math.sqrt(2.0 / (E + H)), size=(E, H)).astype(np.float32)
    Uz = rng.normal(0, math.sqrt(2.0 / (H + H)), size=(H, H)).astype(np.float32)
    Ur = rng.normal(0, math.sqrt(2.0 / (H + H)), size=(H, H)).astype(np.float32)
    Uh = rng.normal(0, math.sqrt(2.0 / (H + H)), size=(H, H)).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    # Output layer: (H, C), (C,)
    Wo = rng.normal(0, math.sqrt(2.0 / (H + C)), size=(H, C)).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass: store intermediates for backprop
            x_emb = emb[xb]      # (B, d, E)
            h = np.zeros((B, H), np.float32)
            # We'll store per-step: x_t, h_prev, z, r, h_tilde, h_new
            xs = []
            hs_prev = []
            zs = []
            rs = []
            h_tildes = []
            for step in range(d):
                x_t = x_emb[:, step, :]          # (B, E)
                h_prev = h
                z = sigmoid(x_t @ Wz + h_prev @ Uz + bz)
                r = sigmoid(x_t @ Wr + h_prev @ Ur + br)
                h_tilde = np.tanh(x_t @ Wh + (r * h_prev) @ Uh + bh)
                h = (1 - z) * h_prev + z * h_tilde
                xs.append(x_t)
                hs_prev.append(h_prev)
                zs.append(z)
                rs.append(r)
                h_tildes.append(h_tilde)

            logits = h @ Wo + bo                 # (B, C)
            # Loss gradient
            g_logits = cross_entropy_grad(logits, yb).astype(np.float32)  # (B, C)

            # Backprop: initialize gradients
            g_emb = np.zeros_like(emb)
            g_Wz = np.zeros_like(Wz); g_Wr = np.zeros_like(Wr); g_Wh = np.zeros_like(Wh)
            g_Uz = np.zeros_like(Uz); g_Ur = np.zeros_like(Ur); g_Uh = np.zeros_like(Uh)
            g_bz = np.zeros_like(bz); g_br = np.zeros_like(br); g_bh = np.zeros_like(bh)
            g_Wo = np.zeros_like(Wo); g_bo = np.zeros_like(bo)

            # Output layer gradients
            g_Wo = h.T @ g_logits
            g_bo = g_logits.sum(axis=0)
            g_h = g_logits @ Wo.T               # (B, H)

            # Backprop through time (unrolled)
            for step in reversed(range(d)):
                x_t = xs[step]
                h_prev = hs_prev[step]
                z = zs[step]
                r = rs[step]
                h_tilde = h_tildes[step]

                # Gradient wrt h_new
                g_h_new = g_h

                # h = (1-z)*h_prev + z*h_tilde
                g_z = g_h_new * (h_tilde - h_prev)          # (B, H)
                g_h_tilde = g_h_new * z
                g_h_prev = g_h_new * (1 - z)

                # z = sigmoid(x_t @ Wz + h_prev @ Uz + bz)
                g_z_pre = g_z * z * (1 - z)                 # (B, H)
                g_Wz += x_t.T @ g_z_pre
                g_Uz += h_prev.T @ g_z_pre
                g_bz += g_z_pre.sum(axis=0)
                g_x_t_z = g_z_pre @ Wz.T
                g_h_prev_z = g_z_pre @ Uz.T

                # r = sigmoid(x_t @ Wr + h_prev @ Ur + br)
                g_r_pre = g_r_pre_dummy = None  # will compute below
                # Actually r used in h_tilde: h_tilde = tanh(x_t @ Wh + (r * h_prev) @ Uh + bh)
                # So we need gradient from h_tilde to r and to h_prev (via r*h_prev)
                g_h_tilde_pre = g_h_tilde * (1 - h_tilde**2)  # (B, H)
                g_Wh += x_t.T @ g_h_tilde_pre
                g_bh += g_h_tilde_pre.sum(axis=0)
                g_x_t_h = g_h_tilde_pre @ Wh.T

                # (r * h_prev) @ Uh
                g_r_h = g_h_tilde_pre @ Uh.T               # (B, H)
                g_r = g_r_h * h_prev                       # (B, H)
                g_h_prev_r = g_r_h * r                     # (B, H)

                # r = sigmoid(x_t @ Wr + h_prev @ Ur + br)
                g_r_pre = g_r * r * (1 - r)                # (B, H)
                g_Wr += x_t.T @ g_r_pre
                g_Ur += h_prev.T @ g_r_pre
                g_br += g_r_pre.sum(axis=0)
                g_x_t_r = g_r_pre @ Wr.T
                g_h_prev_r2 = g_r_pre @ Ur.T

                # Accumulate gradients for x_t and h_prev
                g_x_t = g_x_t_z + g_x_t_h + g_x_t_r
                g_h_prev += g_h_prev_z + g_h_prev_r + g_h_prev_r2

                # Embedding gradient
                # x_t comes from emb[xb[:, step]]
                for b in range(B):
                    g_emb[xb[b, step]] += g_x_t[b]

                # Set g_h for next step
                g_h = g_h_prev

            # L2 regularization gradients
            for p, gp in zip(params, [g_emb, g_Wz, g_Wr, g_Wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_Wo, g_bo]):
                gp += L2 * p

            # Gradient clipping
            total_norm = math.sqrt(sum((g**2).sum() for g in [g_emb, g_Wz, g_Wr, g_Wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_Wo, g_bo]))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                for gp in [g_emb, g_Wz, g_Wr, g_Wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_Wo, g_bo]:
                    gp *= scale

            # Adam update
            t += 1
            grads = [g_emb, g_Wz, g_Wr, g_Wh, g_Uz, g_Ur, g_Uh, g_bz, g_br, g_bh, g_Wo, g_bo]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, d, E, H, C, then arrays in order:
    # emb (C*E), Wz (E*H), Wr, Wh, Uz (H*H), Ur, Uh, bz (H), br, bh, Wo (H*C), bo (C)
    magic = 0x47525531  # GRU1
    header = struct.pack("<5i", magic, d, E, H, C)
    arrays = [emb, Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wo, bo]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-gru inference: ./infer weights.bin in.rec N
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
static inline float tanhf(float x) { return tanhf(x); }  // use standard tanhf

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected size: header(20) + emb(C*E) + Wz(E*H) + Wr(E*H) + Wh(E*H) + Uz(H*H) + Ur(H*H) + Uh(H*H) + bz(H) + br(H) + bh(H) + Wo(H*C) + bo(C)
    long expected = 20 + 4L * (C*E + 3L*E*H + 3L*H*H + 3L*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += C * E;
    const float *Wz = p; p += E * H;
    const float *Wr = p; p += E * H;
    const float *Wh = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *Ur = p; p += H * H;
    const float *Uh = p; p += H * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wo = p; p += H * C;
    const float *bo = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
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
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int k = 0; k < E; k++) {
                    sum_z += x_emb[k] * Wz[k * H + j];
                    sum_r += x_emb[k] * Wr[k * H + j];
                    sum_h += x_emb[k] * Wh[k * H + j];
                }
                for (int k = 0; k < H; k++) {
                    sum_z += h[k] * Uz[k * H + j];
                    sum_r += h[k] * Ur[k * H + j];
                    sum_h += (r[k] * h[k]) * Uh[k * H + j]; // r will be overwritten, need old r? Wait: we compute z, r, h_tilde in order. We need old h for r and z, and r for h_tilde. We'll compute z and r first using old h, then h_tilde using new r.
                }
                // Actually we need to compute z and r using h (old), then h_tilde using r (new) and h (old). So we should compute z and r first, store them, then compute h_tilde.
                z[j] = sigmoidf(sum_z);
                r[j] = sigmoidf(sum_r);
                // h_tilde will be computed after we have all r.
                // But sum_h used h and r. We'll recompute sum_h after r is known? Let's restructure: compute z and r first, then compute h_tilde.
            }
            // Now compute h_tilde using the newly computed r and old h.
            for (int j = 0; j < H; j++) {
                float sum_h = bh[j];
                for (int k = 0; k < E; k++) sum_h += x_emb[k] * Wh[k * H + j];
                for (int k = 0; k < H; k++) sum_h += (r[k] * h[k]) * Uh[k * H + j];
                h_tilde[j] = tanhf(sum_h);
            }
            // Update h
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(x_emb); free(z); free(r); free(h_tilde); free(logits);
    if (x) free(x);
    return 0;
}
```